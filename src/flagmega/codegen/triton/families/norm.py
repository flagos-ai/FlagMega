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


def sm120_norm_call(raw):
    from math import isfinite

    from flagmega.codegen.triton.families.platforms.nvidia.sm120.norm_layout import (
        activation_types,
        scale_types,
        stats_type,
    )
    from flagmega.codegen.triton.layout.native_views import _checked_native_views
    from flagmega.ir import VectorType

    params, attrs = raw["parameters"], raw["semantic_attrs"]
    apply = raw["family"] == "norm_apply"
    formal = "input"
    shape = _static_shape(_buffer(raw, "inputs", formal)["abi"], "logical_shape")
    width = params["hidden_size"]
    if len(shape) != 2 or shape[0] < 1 or width <= 0 or width % 32:
        raise CodegenError("SM120 norm kernels require positive static rows and complete K32 groups.")
    warps, lanes = params["num_warps"], params["vec"]
    if (warps not in (4, 8, 16, 32) or lanes not in (2, 4, 8) or params["tile"] != warps * 32 * lanes
            or attrs["use_mean"] or attrs["axis"] not in (1, -1) or attrs.get("round_before_scale")):
        raise CodegenError("SM120 fast norms require full-row RMS semantics and a valid tile.")
    epsilon = attrs.get("epsilon")
    if apply and (epsilon is None or not isfinite(epsilon) or epsilon <= 0):
        raise CodegenError("SM120 norm apply requires finite positive epsilon.")

    def view(group, name, layouts):
        binding = _buffer(raw, group, name)
        abi = binding["abi"]
        for layout in layouts:
            physical_shape = tuple(d.fixed_value for d in layout.shape)
            dtype = layout.dtype.elem_type if isinstance(layout.dtype, VectorType) else layout.dtype
            if physical_shape == _static_shape(abi, "logical_shape") and dtype.value == abi["scalar_dtype"]:
                return binding, (layout.dtype, physical_shape)
        raise CodegenError(f"SM120 norm kernel has an unsupported view for {name!r}.")

    activations = activation_types(shape[0], width)
    stats = (stats_type(shape[0]),)
    if apply:
        inputs = {"value": view("inputs", formal, activations), "stats": view("inputs", "stats", stats)}
        inputs.update((name, view("inputs", name, scale_types(width))) for name in ("scale", "bias"))
        outputs = {"bf16": view("outputs", "result", activations)}
        aliases = (("bf16", "value"),)
    else:
        inputs = {"source": view("inputs", formal, activations)}
        outputs = {"stats": view("outputs", "result", stats)}
        aliases = ()
    return {
        **_checked_native_views(raw, {**inputs, **outputs}, writable=outputs, label="SM120 norm",
                                alignment=1, exact_aliases=aliases, state_aliases=False),
        "epsilon": epsilon,
    }


_FAST_OPERANDS = {
    "norm_apply": ("value", "stats", "scale", "bias", "bf16", "parameters.hidden_size", "epsilon",
                   "parameters.vec", "parameters.num_warps"),
    "norm_stats": ("source", "stats", "parameters.hidden_size", "parameters.tile",
                   "parameters.vec", "parameters.num_warps"),
}
def template_recipes() -> dict[str, TemplateRecipe]:
    return {
        f"kernels/norm/{family}/platforms/nvidia/sm120/{stem}.py.jinja": native_call_recipe(
            family, variant, "nvidia.sm120.norm_q8", f"{family}_{function_suffix}", operands,
            alias=f"_{family}{alias_suffix}",
        )
        for mapping, stem, variant, function_suffix, alias_suffix in (
            (_FAST_OPERANDS, "fast", "sm120_fast", "sm120_fast", "_fast"),
        )
        for family, operands in mapping.items()
    }
