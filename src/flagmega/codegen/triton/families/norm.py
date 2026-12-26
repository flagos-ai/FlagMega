# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local RMSNorm and native normalization call bindings."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.families.layout.norm import _norm_apply_parameter_offset
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _checked_native_views,
    _logical_dimensions,
    _pointer,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.codegen.triton.synthesizer import TemplateRecipe, native_call_recipe
from flagmega.errors import CodegenError
from flagmega.ir import Node

if TYPE_CHECKING:
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal


class RmsNormCandidateProvider:
    op_names = frozenset({"nn.rms_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.candidates.core import _default_proposal

        contract = vectorization_contract(node)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "vector_schedule": _rms_vector_schedule(
                        contract, implementation.parameters
                    ),
                },
                facts={"local_shard_reduction": True},
            )
            for implementation in context.implementations(
                "rms_norm",
                schedule="local",
                fuse_consumer=False,
            )
        )
        return _default_proposal(context, node, "rms_norm", candidates)


def _rms_vector_schedule(contract, parameters):
    return configured_vector_schedule(
        contract,
        lowering="local_reduction",
        block_size=int(parameters["block_size"]),
    )


def _rms_norm_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    value_logical_shape = _logical_dimensions(value_abi)
    weight_logical_shape = _logical_dimensions(weight_abi)
    if not logical_shape or value_logical_shape != logical_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must have one identical, non-empty "
            "logical shape."
        )
    if not logical_shape[-1].is_fixed or weight_logical_shape != (logical_shape[-1],):
        raise CodegenError(
            "TIR RMSNorm weight must exactly match the normalized last axis: "
            f"expected {(logical_shape[-1],)}, got {weight_logical_shape}."
        )

    local_shape = _static_shape(result_abi, "local_capacity_shape")
    value_local_shape = _static_shape(value_abi, "local_capacity_shape")
    if value_local_shape != local_shape:
        raise CodegenError(
            "TIR RMSNorm value and result must expose the same local shard "
            "capacity; insert explicit Boxing before code generation."
        )
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_shape = tuple(result_abi.get("scalar_lane_shape", ()))
    if lane_count <= 0:
        raise CodegenError("TIR RMSNorm requires a positive scalar lane count.")
    for name, abi in (("value", value_abi), ("weight", weight_abi)):
        if (
            int(abi.get("scalar_lane_count", 1)) != lane_count
            or tuple(abi.get("scalar_lane_shape", ())) != lane_shape
        ):
            raise CodegenError(
                "TIR RMSNorm value/weight/result vector lanes must match; "
                f"{name} differs from the result."
            )

    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, "rms_outer_index"
    )
    physical_inner = (
        "rms_reduction_offsets"
        if lane_count == 1
        else f"((rms_reduction_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((rms_reduction_offsets) % {lane_count})"
    )
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(value_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(result_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    domain = {
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
    }
    reduction_capacity = local_shape[-1] * lane_count
    return {
        "value": _pointer(value),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "partial_stats": None,
        "lane_coordinate": lane_coordinate,
        "outer_capacity": prod(outer_shape, start=1),
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(
            value_abi,
            result_abi,
            domain,
            lane_coordinate=lane_coordinate,
        ),
        "weight_offset": _norm_apply_parameter_offset(
            weight_abi,
            result_abi,
            len(logical_shape) - 1,
            local_coordinates,
            logical_coordinates,
            lane_coordinate,
            "weight",
        ),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "epsilon": repr(float(raw.get("semantic_attrs", {}).get("epsilon", 0.0))),
        "weight_bias": repr(float(raw.get("semantic_attrs", {}).get("weight_bias", 0.0))),
        "tile": _bounded_vector_tile(
            raw["parameters"]["block_size"],
            reduction_capacity,
            name="RMSNorm block_size",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _sm120_norm_q8_call(raw):
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.add_rms_norm_q8_prepare import (
        activation_types,
        q8_type,
        scale_types,
        stats_type,
    )
    from flagmega.dialects.quantized.iq4_xs_q8_1.ops.dual_rms_norm_q8_prepare import dual_q8_type
    from flagmega.ir import VectorType

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    family = raw["family"]
    warps = params["num_warps"]
    source_formal = {"add_rms_norm_q8": "source", "norm_apply_q8": "value", "dual_rms_norm_q8": "left"}.get(
        family, "input"
    )
    activation_shape = _static_shape(_buffer(raw, "inputs", source_formal)["abi"], "logical_shape")
    width = params["hidden_size"]
    if len(activation_shape) != 2 or activation_shape[0] < 1 or width <= 0 or width % 32:
        raise CodegenError("SM120 norm kernels require positive static rows and complete K32 groups.")
    rows = activation_shape[0]
    activations, stats, q8 = activation_types(rows, width), (stats_type(rows),), (q8_type(rows, width),)
    scales = scale_types(width)
    groups_per_warp = params.get("groups_per_warp", 1)
    col_share = params.get("col_share", False)
    num_stages = params.get("num_stages", 3)
    if num_stages not in (1, 3):
        raise CodegenError("SM120 norm kernels require one or three pipeline stages.")

    def view(group, formal, accepted):
        binding = _buffer(raw, group, formal)
        abi = binding["abi"]
        spec = next(
            (
                t
                for t in accepted
                if tuple(d.fixed_value for d in t.shape) == _static_shape(abi, "logical_shape")
                and (t.dtype.elem_type if isinstance(t.dtype, VectorType) else t.dtype).value == abi["scalar_dtype"]
            ),
            None,
        )
        if spec is None:
            raise CodegenError(f"SM120 norm kernel has an unsupported view for {formal!r}.")
        return binding, (spec.dtype, tuple(dim.fixed_value for dim in spec.shape))

    epsilon = attrs.get("epsilon")
    dual = attrs.get("dual_output", False)
    if family == "dual_rms_norm_q8":
        if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
            raise CodegenError("Invalid SM120 dual RMSNorm Q8 geometry.")
        inputs = {name: view("inputs", name, accepted)
                  for name, accepted in (("left", activations), ("left_scale", scales),
                                         ("right", activations), ("right_scale", scales))}
        outputs = {"q8": view("outputs", "result", (dual_q8_type(rows, width),))}
        aliases = ()
    elif family in {"norm_apply_q8", "norm_apply"}:
        inputs = {"value": view("inputs", source_formal, activations),
                  "stats": view("inputs", "stats", stats),
                  "scale": view("inputs", "scale", scales)}
        if family == "norm_apply_q8":
            if (type(dual) is not bool or type(col_share) is not bool
                    or warps not in ((2, 4, 8) if col_share else (4, 8, 16))
                    or groups_per_warp not in ((1, 2) if col_share else (1, 2, 4))
                    or width % (warps * 32 * groups_per_warp)):
                raise CodegenError("Invalid SM120 norm apply Q8 geometry or dual output.")
            outputs = {"q8": view("outputs", "result_1" if dual else "result", q8)}
            if dual:
                outputs["bf16"] = view("outputs", "result_0", activations)
        else:
            inputs["bias"] = view("inputs", "bias", scales)
            outputs = {"bf16": view("outputs", "result", activations)}
        aliases = (("bf16", "value"),)
    elif family == "norm_stats":
        inputs = {"source": view("inputs", source_formal, activations)}
        outputs = {"stats": view("outputs", "result", stats)}
        aliases = ()
    else:
        inputs = {"source": view("inputs", source_formal, activations),
                  "addend": view("inputs", "addend", activations)}
        outputs = {"residual": view("outputs", "result_0", activations)}
        aliases = (("residual", "source"), ("residual", "addend"))
        if family == "add_rms_norm_q8":
            if warps not in (8, 16, 32) or width % (warps * 32) or type(params["keep_in_regs"]) is not bool:
                raise CodegenError("Invalid SM120 residual RMSNorm Q8 geometry.")
            inputs["scale"] = view("inputs", "scale", scales)
            outputs["q8"] = view("outputs", "result_1", q8)
        else:
            outputs["stats"] = view("outputs", "result_1", stats)
    _validate_sm120_norm(raw, params, attrs, outputs, warps, epsilon)
    pointers = _checked_native_views(raw, {**inputs, **outputs}, writable=outputs, label="SM120 norm",
                                alignment=1, exact_aliases=aliases, state_aliases=False)
    if family == "norm_apply_q8" and not dual:
        pointers = {**pointers, "bf16": pointers["value"]}
    return {
        **pointers,
        "epsilon": epsilon, "dual_output": dual, "rows": rows,
        "groups_per_warp": groups_per_warp, "col_share": col_share, "num_stages": num_stages,
    }


def _validate_sm120_norm(raw, params, attrs, outputs, warps, epsilon):
    from math import isfinite

    if raw["variant"] == "sm120_fast" and (warps not in (4, 8, 16, 32) or params["vec"] not in (2, 4, 8)
            or params["tile"] != warps * 32 * params["vec"]
            or attrs["use_mean"] or attrs["axis"] not in (1, -1) or attrs.get("round_before_scale")):
        raise CodegenError("SM120 fast norms require full-row RMS semantics and a valid tile.")
    requires_epsilon = "q8" in outputs or raw["family"] == "norm_apply"
    if requires_epsilon and (epsilon is None or not isfinite(epsilon) or epsilon <= 0):
        raise CodegenError("SM120 norm apply requires finite positive epsilon.")
    if "q8" in outputs:
        q8_abi = outputs["q8"][0]["abi"]
        if q8_abi["pool_byte_offset"] % 4 or q8_abi["alignment_bytes"] % 4:
            raise CodegenError("SM120 Q8 headers require 4-byte alignment.")

_FAST_OPERANDS = {
    "norm_apply": ("value", "stats", "scale", "bias", "bf16", "parameters.hidden_size", "epsilon",
                   "parameters.vec", "parameters.num_warps"),
    "norm_stats": ("source", "stats", "parameters.hidden_size", "parameters.tile",
                   "parameters.vec", "parameters.num_warps"),
    "add_norm_stats": ("source", "addend", "residual", "stats", "parameters.hidden_size", "parameters.tile",
                       "parameters.vec", "parameters.num_warps"),
}
_Q8_OPERANDS = {
    "add_rms_norm_q8": ("source", "addend", "scale", "residual", "q8", "parameters.hidden_size", "epsilon",
                       "parameters.num_warps", "parameters.keep_in_regs"),
    "dual_rms_norm_q8": ("left", "left_scale", "right", "right_scale", "q8", "parameters.hidden_size", "epsilon",
                        "parameters.num_warps", "parameters.keep_in_regs"),
    "norm_apply_q8": ("value", "stats", "scale", "q8", "bf16", "parameters.hidden_size", "epsilon", "dual_output",
                      "parameters.num_warps", "rows", "groups_per_warp", "col_share"),
}


def template_recipes() -> dict[str, TemplateRecipe]:
    return {
        f"kernels/norm/{family}/platforms/nvidia/sm120/{stem}.py.jinja": native_call_recipe(
            family, variant, "nvidia.sm120.norm_q8", f"{family}_{function_suffix}", operands,
            alias=f"_{family}{alias_suffix}",
        )
        for mapping, stem, variant, function_suffix, alias_suffix in (
            (_FAST_OPERANDS, "fast", "sm120_fast", "sm120_fast", "_fast"),
            (_Q8_OPERANDS, "fused", "sm120_fused", "sm120", ""),
        )
        for family, operands in mapping.items()
    }
