# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed call rendering for bufferized Triton."""

from __future__ import annotations

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _bounded_vector_tile,
    _flattened_buffers,
    _pointer,
    _scalar_expression,
    _static_shape,
    _unflattened_coordinates,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _REMOTE_PEER_VARIABLE as _REMOTE_PEER_VARIABLE,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _boxing_is_local_narrowing as _boxing_is_local_narrowing,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _boxing_iteration_domain as _boxing_iteration_domain,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _boxing_leaf_crossing_chip_axes as _boxing_leaf_crossing_chip_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _compact_source_coordinates as _compact_source_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _cross_chip_remote_source as _cross_chip_remote_source,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _device_rank_expression as _device_rank_expression,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _group_member_coordinates as _group_member_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _physical_component_owner as _physical_component_owner,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _placement_abi as _placement_abi,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _replicated_owner_coordinates as _replicated_owner_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _source_owner_coordinates as _source_owner_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _group_owner_expression_for_axes as _group_owner_expression_for_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _linear_owner_expression as _linear_owner_expression,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _mesh_group_member_expression_for_axes as _mesh_group_member_expression_for_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _partial_group_owner_expression as _partial_group_owner_expression,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _partial_group_owner_expression_for_axes as _partial_group_owner_expression_for_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _single_partial_hierarchy_axis as _single_partial_hierarchy_axis,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_partial import (
    _partial_boxing_leaf as _partial_boxing_leaf,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _chip_local_owner_group as _chip_local_owner_group,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _has_partial as _has_partial,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _mesh_coordinate as _mesh_coordinate,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _mesh_rank as _mesh_rank,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _serialized_fixed_dimension as _serialized_fixed_dimension,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_remote_partial import (
    _cross_chip_partial_source as _cross_chip_partial_source,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_remote_partial import (
    _element_selected_chip_axes as _element_selected_chip_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_remote_partial import (
    _element_selected_partial_source as _element_selected_partial_source,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_remote_partial import (
    _partial_group_axis_split as _partial_group_axis_split,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import (
    _cross_chip_boxing_source as _cross_chip_boxing_source,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import (
    _relayouts_destination_owners as _relayouts_destination_owners,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import (
    _split_hierarchy_axes as _split_hierarchy_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import (
    _split_stage_map as _split_stage_map,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split_policy import (
    _invert_split_axis as _invert_split_axis,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split_policy import (
    _invert_split_policy as _invert_split_policy,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_unique_writer import (
    _distributed_split_ordinal as _distributed_split_ordinal,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_unique_writer import (
    _distributed_unique_writer_active as _distributed_unique_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_unique_writer import (
    _distributed_unique_writer_index as _distributed_unique_writer_index,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_unique_writer import (
    _owner_local_operand_offset as _owner_local_operand_offset,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _canonical_writer_active as _canonical_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _chip_local_unique_writer_active as _chip_local_unique_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _exclusive_participation_active as _exclusive_participation_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _reduced_destination_writer_active as _reduced_destination_writer_active,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _tensor_output_writer_active as _tensor_output_writer_active,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.errors import CodegenError


@register_builtin_family_encoder('distributed_boxing')
def _boxing_call(raw) -> dict[str, object]:
    from flagmega.compiler.core.codegen.triton.layout.fusion import decode_fusion_attrs, emit_body, raw_semantics
    from flagmega.ir.fusion.op_fusion import has_ops

    sources = _flattened_buffers(raw, "inputs")
    results = _flattened_buffers(raw, "outputs")
    transitions = tuple(
        str(value) for value in raw["parameters"].get("leaf_transitions", ())
    )
    if len(sources) != len(results) or len(sources) != len(transitions):
        raise CodegenError(
            "TIR Boxing leaf transitions must match its flattened input/output "
            f"buffers: {len(transitions)} != {len(sources)} != {len(results)}."
        )
    base_type = None
    attrs = decode_fusion_attrs(raw["semantic_attrs"])
    if has_ops(attrs):
        attrs, base, _ = raw_semantics(raw)
        base_type = base.type
        if len(sources) != 1:
            raise CodegenError("Numeric Boxing PostOps require one tensor leaf.")
    leaves = tuple(
        _boxing_leaf(source, result, transition, raw, target_type=base_type)
        for source, result, transition in zip(
            sources, results, transitions, strict=True
        )
    )
    if base_type is not None:
        body, = attrs["post_ops"]
        for leaf in leaves:
            if leaf["reduction"]:
                raise CodegenError("Numeric Boxing PostOps cannot cross a partial reduction.")
            source = leaf["source"] if leaf.get("source_is_scalar") else "boxing_value"
            lines, value = emit_body(body, source, "_fm_boxing_post")
            leaf.update(fusion_post_lines=lines, fusion_post_value=value)
    # Preserve the convenient scalar-leaf descriptor fields used by existing
    # diagnostics while making tuple leaves first-class for source emission.
    return {**(leaves[0] if len(leaves) == 1 else {}), "leaves": leaves}


def _boxing_leaf(source, result, transition: str, raw, *, target_type=None) -> dict[str, object]:
    source_abi = source["abi"]
    result_abi = result["abi"]
    if transition not in {
        "identity", "tensor_load", "tensor_store", "gather_reduce_scatter",
    }:
        raise CodegenError(f"TIR Boxing has unknown leaf transition {transition!r}.")
    if _has_partial(result_abi):
        raise CodegenError(
            "TIR Boxing cannot create a partial value from a materialized source."
        )
    source_lanes = int(source_abi["scalar_lane_count"])
    result_lanes = int(result_abi["scalar_lane_count"])
    if (
        source_lanes != result_lanes
        or tuple(source_abi.get("scalar_lane_shape", ()))
        != tuple(result_abi.get("scalar_lane_shape", ()))
    ):
        raise CodegenError("TIR Boxing source/result vector lanes must match.")
    source_is_scalar = str(source_abi.get("storage")) == "scalar"
    result_is_scalar = str(result_abi.get("storage")) == "scalar"
    if source_is_scalar or result_is_scalar:
        if (
            not source_is_scalar
            or result_is_scalar
            or transition not in {"tensor_load", "tensor_store"}
            or source_lanes != 1
            or _static_shape(source_abi, "logical_shape")
            or _static_shape(result_abi, "logical_shape")
        ):
            raise CodegenError(
                "Scalar Boxing requires one rank-zero "
                "runtime/compile-time value into a materialized rank-zero tensor."
            )
        result_offset = (
            emit_global_scalar_offset(result_abi, ())
            if str(result_abi.get("coordinate_space")) == "canonical_global"
            else emit_local_scalar_offset(result_abi, ())
        )
        return {
            "transition": transition,
            "reduction": False,
            "mode": "scalar_load",
            "source_is_scalar": True,
            "source": _scalar_expression(source),
            "result": _pointer(result),
            "capacity": 1,
            "source_offset": "0",
            "result_offset": result_offset,
            "active": "True",
            "writer_active": _canonical_writer_active(result_abi),
            "tile": 1,
        }
    if _has_partial(source_abi):
        return _partial_boxing_leaf(
            source, result, transition, raw, lane_count=source_lanes
        )
    source_space = str(source_abi["coordinate_space"])
    result_space = str(result_abi["coordinate_space"])
    crossing = _boxing_leaf_crossing_chip_axes(source_abi, result_abi, target_type=target_type)
    mode, iteration_abi, logical_abi = _boxing_iteration_domain(
        crossing, result_space, result_abi, source_space, transition, source_abi, target_type, source
    )
    local_shape = _static_shape(iteration_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * source_lanes
    physical_flat = (
        "boxing_offsets"
        if source_lanes == 1
        else f"((boxing_offsets) // {source_lanes})"
    )
    lane_coordinate = (
        None
        if source_lanes == 1
        else f"((boxing_offsets) % {source_lanes})"
    )
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(iteration_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(logical_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    remote = (
        _cross_chip_boxing_source(
            source_abi, crossing, mode=mode,
            logical_coordinates=logical_coordinates,
            lane_coordinate=lane_coordinate,
        )
        if crossing else {}
    )
    source_pointer = _pointer(source)
    if crossing:
        remote["remote_local_base"] = emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        )
        source_offset = remote["remote_source_offset"]
    elif mode == "local_gather":
        source_offset = _owner_local_operand_offset(source_abi, logical_coordinates, lane_coordinate)
    elif mode == "chip_gather":
        from flagmega.compiler.core.codegen.triton.layout.cooperative_access import chip_peer_pointer
        source_coordinates, owner_coordinates, _ = _source_owner_coordinates(source_abi, logical_coordinates)
        source_pointer = chip_peer_pointer(source, owner_coordinates, owner="Boxing chip gather")
        source_offset = emit_local_scalar_offset(source_abi, source_coordinates,
            lane_coordinate=lane_coordinate, shard_coordinates=owner_coordinates)
    elif mode in {"scatter", "local_copy"}:
        source_offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        source_offset = emit_global_scalar_offset(
            source_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    if mode in {"gather", "local_copy", "local_gather", "chip_gather"}:
        result_offset = emit_local_scalar_offset(
            result_abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        result_offset = emit_global_scalar_offset(
            result_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    return {
        "transition": transition,
        "reduction": False,
        "mode": mode,
        "source": source_pointer,
        "result": _pointer(result),
        "capacity": scalar_capacity,
        "source_offset": source_offset,
        "result_offset": result_offset,
        "active": active,
        **remote,
        "writer_active": (
            _canonical_writer_active(result_abi, iteration_abi=iteration_abi)
            if result_space == "canonical_global"
            else "True"
        ),
        "tile": _bounded_vector_tile(
            raw["parameters"]["tile"], scalar_capacity, name="Boxing tile"
        ),
    }
