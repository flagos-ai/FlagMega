# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton local domains."""

from __future__ import annotations

import re
from collections.abc import Mapping
from math import prod

from flagmega.abi.package.dim_format import emit_dimension
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _static_shape, _unflattened_coordinates
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    simplify_active_predicate,
)
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, is_fully_replicated, local_shard_descriptor, type_from_data


def _local_domain(
    abi: Mapping[str, object], flat_coordinate: str
) -> dict[str, object]:
    """Build one dense owner-local iteration domain from a buffer ABI.

    This is deliberately independent of the concrete SBP.  Split staging only
    changes active bounds and local-to-global address expressions; ordinary
    kernel loops always start at local coordinate zero.
    """

    shape = _static_shape(abi, "local_capacity_shape")
    local_coordinates = _unflattened_coordinates(shape, flat_coordinate)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    return {
        "capacity": prod(shape),
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "active": active,
    }


def _scalar_local_domain(
    abi: Mapping[str, object],
    flat_coordinate: str,
    *,
    row_coordinate: str | None = None,
    reduction_axis: int | None = None,
    bounded: bool = False,
) -> dict[str, object]:
    """Build an owner-local domain whose induction variable counts scalars.

    ``local_capacity_shape`` describes physical vector elements.  Kernels that
    perform scalar arithmetic must additionally iterate the element-type lanes
    and pass the lane coordinate to physical addressing.

    With ``row_coordinate`` the domain splits the leading rows (indexed by the
    caller's ``row_coordinate`` loop variable) from a flattened reduction suffix
    (``capacity`` covers one such suffix). The split falls at ``reduction_axis``
    -- the last axis when unset (single-axis normalization), or an earlier axis
    for suffix normalization, so the whole ``shape[reduction_axis:]`` contributes
    to one row's reduction. ``_unflattened_coordinates`` is the identity on a
    single-axis suffix, so the default stays byte-identical to the last-axis form.
    """

    # Only use the flat capacity as a proof when the caller guards every
    # access with an explicit flat tail mask.
    shape = _static_shape(abi, "local_capacity_shape")
    lane_count = int(abi.get("scalar_lane_count", 1))
    if lane_count <= 0:
        raise CodegenError("A scalar local domain requires positive vector lanes.")
    physical_flat = (
        flat_coordinate
        if lane_count == 1
        else f"(({flat_coordinate}) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"(({flat_coordinate}) % {lane_count})"
    )
    if row_coordinate is not None:
        split = len(shape) - 1 if reduction_axis is None else reduction_axis
        row_coordinates = _unflattened_coordinates(shape[:split], row_coordinate)
        suffix_coordinates = _unflattened_coordinates(shape[split:], physical_flat)
        local_coordinates = (*row_coordinates, *suffix_coordinates)
        active = " & ".join(
            f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
            for axis, coordinate in enumerate(local_coordinates)
        ) or "True"
        logical_coordinates = tuple(
            emit_logical_coordinate(abi, axis, local_coordinates)
            for axis in range(len(shape))
        )
        return {
            "capacity": prod(shape[split:], start=1) * lane_count,
            "local_coordinates": local_coordinates,
            "logical_coordinates": logical_coordinates,
            "lane_coordinate": lane_coordinate,
            "active": active,
        }
    local_coordinates = _unflattened_coordinates(shape, physical_flat)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    capacity = prod(shape) * lane_count
    bounds = {flat_coordinate: capacity} if bounded else None
    return {
        "capacity": capacity,
        "bounded_vars": bounds,
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "lane_coordinate": lane_coordinate,
        "active": simplify_active_predicate(active, bounded_vars=bounds, _truncating=True) if bounded else active,
    }


def _same_local_mapping(
    lhs: Mapping[str, object], rhs: Mapping[str, object]
) -> bool:
    return (
        tuple(lhs["local_capacity_shape"])
        == tuple(rhs["local_capacity_shape"])
        and tuple(lhs["logical_coordinate_expressions"])
        == tuple(rhs["logical_coordinate_expressions"])
    )


def _same_suffix_local_mapping(
    operand: Mapping[str, object], result: Mapping[str, object]
) -> bool:
    """Return whether a broadcast suffix operand shares the result mapping."""

    operand_shape = tuple(operand["local_capacity_shape"])
    result_shape = tuple(result["local_capacity_shape"])
    rank = len(operand_shape)
    if rank > len(result_shape) or operand_shape != result_shape[-rank:]:
        return False
    operand_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(value))
        for value in operand["logical_coordinate_expressions"]
    )
    result_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(value))
        for value in result["logical_coordinate_expressions"][-rank:]
    )
    return operand_mapping == result_mapping


def _same_axis_mapping(
    lhs: Mapping[str, object],
    rhs: Mapping[str, object],
    lhs_axes,
    rhs_axes,
) -> bool:
    lhs_values = tuple(lhs["logical_coordinate_expressions"])
    rhs_values = tuple(rhs["logical_coordinate_expressions"])
    lhs_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(lhs_values[index]))
        for index in lhs_axes
    )
    rhs_mapping = tuple(
        re.sub(r"local_coord_\d+", "local_coord", str(rhs_values[index]))
        for index in rhs_axes
    )
    return lhs_mapping == rhs_mapping


def _contiguous_local_offset_in_domain(
    operand_abi: Mapping[str, object],
    domain: Mapping[str, object],
    *,
    lane_coordinate: str | None,
) -> str:
    """Address a compact operand using another layout's logical coordinates.

    This is the regular inverse of ``LocalShardDescriptor.map_local_to_global``
    for contiguous shard regions.  It is used by gather/reduce/scatter kernels
    whose work assignment follows the destination, while each partial owner
    still stores a dense compact source component.  Block-cyclic or otherwise
    non-contiguous layouts require a distinct implementation and are rejected
    rather than being treated as dense by accident.
    """

    distributed_data = operand_abi.get("distributed_type")
    if not isinstance(distributed_data, Mapping):
        raise CodegenError(
            "A compact cross-layout access requires a DistributedType ABI."
        )
    operand_type = type_from_data(distributed_data)
    if not isinstance(operand_type, DistributedType):
        raise CodegenError(
            "A compact cross-layout access must describe a distributed tensor."
        )
    descriptor = local_shard_descriptor(
        operand_type, _mesh_coordinates(operand_type.placement.rank)
    )
    region = descriptor.contiguous_region
    if region is None:
        raise CodegenError(
            "Cross-layout partial access requires contiguous source shards; "
            "select a block-cyclic implementation for this distribution."
        )
    logical_coordinates = tuple(domain["logical_coordinates"])
    if len(logical_coordinates) != len(region.offset):
        raise CodegenError(
            "Cross-layout partial access rank differs from its work domain."
        )
    local_coordinates = tuple(
        f"(({logical}) - ({emit_dimension(offset)}))"
        for logical, offset in zip(
            logical_coordinates, region.offset, strict=True
        )
    )
    return emit_local_scalar_offset(
        operand_abi,
        local_coordinates,
        lane_coordinate=lane_coordinate,
    )


def _access_in_result_domain(
    operand_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
    domain: Mapping[str, object],
    *,
    lane_coordinate: str | None = None,
) -> str:
    """Address an elementwise operand from the result's local coordinates."""

    if str(operand_abi["coordinate_space"]) == "canonical_global":
        return emit_global_scalar_offset(
            operand_abi,
            domain["logical_coordinates"],
            lane_coordinate=lane_coordinate,
            bounded_vars=domain.get("bounded_vars"),
        )
    if not _same_local_mapping(operand_abi, result_abi):
        distributed = operand_abi.get("distributed_type")
        if (
            isinstance(distributed, Mapping)
            and distributed.get("kind") == "distributed"
            and tuple(operand_abi["logical_shape"]) == tuple(result_abi["logical_shape"])
            and is_fully_replicated(type_from_data(distributed))
        ):
            # Every owner already contains the complete logical tensor. A
            # consumer's narrower shard therefore indexes this private copy
            # by logical coordinates; it does not require a communication op.
            return emit_local_scalar_offset(
                operand_abi, domain["logical_coordinates"], lane_coordinate=lane_coordinate,
                bounded_vars=domain.get("bounded_vars"),
            )
        raise CodegenError(
            "Elementwise local operands use different owner mappings; insert "
            "an explicit Boxing before code generation."
        )
    return emit_local_scalar_offset(
        operand_abi,
        domain["local_coordinates"],
        lane_coordinate=lane_coordinate,
        bounded_vars=domain.get("bounded_vars"),
    )


def supports_vectorized_q8(descriptor):
    """The native vectorized Q8_0 template is qualified on this architecture."""
    return descriptor["target_architecture"] == "sm120"


def _mesh_coordinates(rank: int) -> tuple[str, ...]:
    if rank <= 0:
        raise CodegenError("Triton distributed ABI requires a positive mesh rank.")
    if rank == 2:
        return ("shard_y", "shard_x")
    return tuple(f"shard_coord{axis}" for axis in range(rank))
