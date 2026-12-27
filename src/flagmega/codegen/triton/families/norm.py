# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Owner-local RMSNorm and native normalization call bindings."""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.codegen.triton.families.layout.norm import _norm_apply_parameter_offset
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.layout.reduction_domain import local_reduction_domain
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _active_prefix_size,
    _bounded_vector_tile,
    _buffer,
    _logical_dimensions,
    _pointer,
    _static_shape,
    _tensor_type,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import CodegenError
from flagmega.ir import Node
from flagmega.ir.ops.nn.norm.l2_normalization import L2Normalization
from flagmega.ir.types.axis import normalize_axis

if TYPE_CHECKING:
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal


class RmsNormCandidateProvider:
    op_names = frozenset({"nn.rms_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.candidates.core import _default_proposal
        from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_row_tile, uses_fixed_tensor_tiles
        from flagmega.ir.types.distributed_inference import tensor_of

        contract = vectorization_contract(node)
        row_tile = None
        if uses_fixed_tensor_tiles(node, context):
            out_tensor = tensor_of(node.type)
            if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
                row_tile = fixed_row_tile(prod(dim.fixed_value for dim in out_tensor.shape[:-1]), context)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    "vector_schedule": _rms_vector_schedule(
                        contract, implementation.parameters
                    ),
                    **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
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
    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_row_partition

    outer_capacity = prod(outer_shape, start=1)
    reduction_capacity = local_shape[-1] * lane_count
    row_tile = raw["parameters"].get("fixed_row_tile")
    base_block = raw["parameters"]["block_size"]
    block_size = max(int(base_block), 1024) if row_tile is not None else base_block
    row_partition = (
        {"task_partition": fixed_row_partition(outer_capacity, row_tile)}
        if row_tile is not None and outer_capacity > row_tile
        else {}
    )
    return {
        **row_partition,
        "value": _pointer(value),
        "weight": _pointer(weight),
        "result": _pointer(result),
        "partial_stats": None,
        "lane_coordinate": lane_coordinate,
        "outer_capacity": outer_capacity,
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
            block_size,
            reduction_capacity,
            name="RMSNorm block_size",
        ),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def l2_normalization_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer
    from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active

    source = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    attrs = L2Normalization.normalize_attrs(raw["semantic_attrs"])
    value_type = _tensor_type(source["abi"])
    if L2Normalization.infer_type((Node("input", "builtin.var", (), value_type),), attrs) != _tensor_type(
        result["abi"]
    ):
        raise CodegenError("L2Normalization result ABI disagrees with its reduction contract.")
    axes = tuple(normalize_axis(axis, len(source["abi"]["local_capacity_shape"])) for axis in attrs["axes"])
    domain = local_reduction_domain(source["abi"], axes, int(raw["parameters"]["elements_per_program"]),
                                    dynamic_rows=raw.get("corex_dynamic", False))
    group = attrs.get("reduction_group_size", 1)
    groups = domain["capacity"] // group
    grouped_domain = local_reduction_domain(source["abi"], axes, int(raw["parameters"]["elements_per_program"]),
                                            reduction_index="_fm_group_offsets")
    return {**domain, "source": _pointer(source), "result": _pointer(result),
            "reduction_group_size": group, "group_tile": 1 << (max(groups, 1) - 1).bit_length(),
            "group_active": grouped_domain["active"],
            "group_source_offset": emit_local_scalar_offset(source["abi"], grouped_domain["coordinates"]),
            "source_offset": emit_local_scalar_offset(source["abi"], domain["coordinates"]),
            "result_offset": emit_local_scalar_offset(result["abi"], domain["coordinates"]),
            "writer_active": _canonical_writer_active(result["abi"]),
            "epsilon": repr(attrs["epsilon"]), "epsilon_add": attrs["epsilon_mode"] == "add",
            "accurate_math": attrs.get("math_mode", "fast") == "accurate",
            "reciprocal_multiply": attrs["division_mode"] == "reciprocal_multiply"}


class LayerNormCandidateProvider:
    op_names = frozenset({"nn.layer_norm"})

    def propose(self, node: Node, context: TritonCandidateContext) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.candidates.core import _default_proposal
        from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_row_tile, uses_fixed_tensor_tiles
        from flagmega.ir.types.distributed_inference import tensor_of

        row_tile = None
        if uses_fixed_tensor_tiles(node, context):
            out_tensor = tensor_of(node.type)
            if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
                row_tile = fixed_row_tile(prod(dim.fixed_value for dim in out_tensor.shape[:-1]), context)
        candidates = tuple(
            context.configure_implementation(
                implementation,
                semantic_parameters={
                    **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
                },
                facts={"local_shard_reduction": True},
            )
            for implementation in context.implementations("layer_norm", schedule="local")
        )
        return _default_proposal(context, node, "layer_norm", candidates)


def _layer_norm_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_row_partition

    value = _buffer(raw, "inputs", "input")
    scale = _buffer(raw, "inputs", "scale")
    bias = _buffer(raw, "inputs", "bias")
    result = _buffer(raw, "outputs", "result")
    value_abi, scale_abi, bias_abi, result_abi = value["abi"], scale["abi"], bias["abi"], result["abi"]
    logical_shape = _logical_dimensions(result_abi)
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    outer_shape = local_shape[:-1]
    outer_coordinates = _unflattened_coordinates(outer_shape, "ln_outer_index")
    physical_inner = "ln_offsets" if lane_count == 1 else f"((ln_offsets) // {lane_count})"
    lane_coordinate = None if lane_count == 1 else f"((ln_offsets) % {lane_count})"
    local_coordinates = (*outer_coordinates, physical_inner)
    logical_coordinates = tuple(
        emit_logical_coordinate(result_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    source_active = " & ".join(
        f"(({c}) < ({emit_active_extent(value_abi, ax)}))" for ax, c in enumerate(local_coordinates)
    ) or "True"
    result_active = " & ".join(
        f"(({c}) < ({emit_active_extent(result_abi, ax)}))" for ax, c in enumerate(local_coordinates)
    ) or "True"
    domain = {"local_coordinates": local_coordinates, "logical_coordinates": logical_coordinates}
    outer_capacity = prod(outer_shape, start=1)
    reduction_capacity = local_shape[-1] * lane_count
    row_tile = raw["parameters"].get("fixed_row_tile")
    base_block = raw["parameters"]["block_size"]
    block_size = max(int(base_block), 1024) if row_tile is not None else base_block
    row_partition = (
        {"task_partition": fixed_row_partition(outer_capacity, row_tile)}
        if row_tile is not None and outer_capacity > row_tile
        else {}
    )
    attrs = raw.get("semantic_attrs", {})
    axis = len(logical_shape) - 1
    return {
        **row_partition,
        "value": _pointer(value),
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "result": _pointer(result),
        "outer_capacity": outer_capacity,
        "reduction_capacity": reduction_capacity,
        "normalization_size": logical_shape[-1].fixed_value * lane_count,
        **({"active_outer": _active_prefix_size(result_abi, -1)} if result_abi.get("active_shape_data") else {}),
        "active": f"({source_active}) & ({result_active})",
        "writer_active": _canonical_writer_active(result_abi),
        "value_offset": _access_in_result_domain(value_abi, result_abi, domain, lane_coordinate=lane_coordinate),
        "scale_offset": _norm_apply_parameter_offset(
            scale_abi, result_abi, axis, local_coordinates, logical_coordinates, lane_coordinate, "scale",
        ),
        "bias_offset": _norm_apply_parameter_offset(
            bias_abi, result_abi, axis, local_coordinates, logical_coordinates, lane_coordinate, "bias",
        ),
        "result_offset": emit_local_scalar_offset(result_abi, local_coordinates, lane_coordinate=lane_coordinate),
        "epsilon": repr(float(attrs.get("epsilon", 1e-6))),
        "use_mean": bool(attrs.get("use_mean", True)),
        "round_before_scale": bool(attrs.get("round_before_scale", False)),
        "tile": _bounded_vector_tile(block_size, reduction_capacity, name="LayerNorm block_size"),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def tile_implementations():
    return (
        TritonImplementation(
            "tir.rms_norm.local",
            "rms_norm",
            "local",
            {"block_size": 128},
            contract={"schedule": "local", "fuse_consumer": False},
            facts={"portable_triton": True},
        ),
        TritonImplementation(
            "tir.layer_norm.local",
            "layer_norm",
            "local",
            {"block_size": 128},
            contract={"schedule": "local"},
            facts={"portable_triton": True},
        ),
    )
