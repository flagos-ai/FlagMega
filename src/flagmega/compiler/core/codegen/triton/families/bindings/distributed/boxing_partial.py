# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing partial."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _bounded_vector_tile,
    _pointer,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _boxing_leaf_crossing_chip_axes,
    _compact_source_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _group_owner_expression_for_axes,
    _partial_group_owner_expression_for_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_remote_partial import (
    _cross_chip_partial_source,
    _element_selected_chip_axes,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split import (
    _relayouts_destination_owners,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_writers import (
    _reduced_destination_writer_active,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.errors import CodegenError


def _partial_boxing_leaf(
    source,
    result,
    transition: str,
    raw,
    *,
    lane_count: int,
) -> dict[str, object]:
    from flagmega.compiler.core.codegen.triton.kernels.distributed.distributed_boxing.reduction import (
        partial_reduction_context,
    )

    source_abi = source["abi"]
    result_abi = result["abi"]
    if transition != "gather_reduce_scatter":
        raise CodegenError(
            "A partial Boxing source requires gather_reduce_scatter."
        )
    if str(source_abi.get("storage_kind")) not in {"compact_per_owner", "compact_per_chip"}:
        raise CodegenError(
            "Partial Boxing requires one compact source component per owner."
        )
    # A plain tensor also exposes the complete logical address space, even
    # though its distributed-storage enum is compact_local. Physical sharing
    # distinguishes one chip-wide tensor from a private full-shaped replica.
    canonical_result = str(result_abi.get("storage_kind")) == "canonical_global" or (
        result_abi.get("distributed_type") is None
        and result_abi.get("coordinate_space") == "canonical_global"
        and result_abi.get("memory_sharing_scope") == "chip"
    )
    routed = False
    if not canonical_result:
        # A private destination needs the reduced value on every owner, not
        # just the unique writer used for shared canonical storage. Matching
        # logical maps permit the same source-group reduction directly into
        # its local (or parent-backed local) destination coordinates.
        source_distribution = source_abi.get("distributed_type") or {}
        result_distribution = result_abi.get("distributed_type") or {}
        matching_placement = (
            not result_distribution
            or source_distribution.get("placement") == result_distribution.get("placement")
        )
        matching_map = all(
            tuple(source_abi[key]) == tuple(result_abi[key])
            for key in (
                "local_capacity_shape", "logical_coordinate_expressions", "active_shape_expressions",
            )
        )
        if (
            str(result_abi.get("coordinate_space")) not in {"local", "parent_shard_local", "canonical_global"}
            or not matching_placement
        ):
            raise CodegenError(
                "Partial Boxing requires a destination on the source placement."
            )
        routed = not matching_map
    elif _relayouts_destination_owners(source_abi, result_abi):
        # Addressing shared canonical storage by logical coordinate makes a
        # source-domain sweep write every byte of the destination, so the bytes
        # look complete.  But the sweep writes them under the *source's* owner
        # map, so a destination axis the source splits differently gets its
        # elements from the wrong block.  Every later reader addresses the
        # destination's map, and the hazard analysis -- reading the declared
        # destination type -- proves a block-local hazard, so no chip
        # rendezvous separates them.  Enumerating the destination keeps each
        # block the writer of its own shard, which is what the result type
        # promises its readers.
        routed = True
    if raw.get("facts", {}).get("require_cooperative_remote_reduce", False):
        if not canonical_result or result_abi.get("memory_sharing_scope") != "chip":
            raise CodegenError("Cooperative peer reduction requires a chip-shared canonical result.")
        # The selected implementation assigns disjoint destination tiles to
        # CTAs, independently of the source's split owners. Derive peer and
        # component addresses from those destination coordinates; changing
        # only the loop stride would keep the executing CTA's source shard.
        routed = True
    owner_stride = int(source_abi.get("component_stride_scalar_elements", 0))
    if owner_stride <= 0:
        raise CodegenError("Partial Boxing source has no owner component stride.")
    distributed = source_abi.get("distributed_type")
    assert isinstance(distributed, Mapping)
    partial = distributed.get("partial")
    assert isinstance(partial, Mapping)
    axes = tuple(int(value) for value in partial.get("axes", ()))
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial Boxing source has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if source_abi.get("storage_kind") == "compact_per_chip" and any(
        str(placement.get("hierarchy_levels", ""))[axis] == "b" for axis in axes
    ):
        raise CodegenError("Chip-compact partial Boxing requires chip-only partial axes.")
    crossing = _boxing_leaf_crossing_chip_axes(source_abi, result_abi)
    # A crossing chip axis outside the reduction group makes this chip's source
    # region cover only its own share of the destination, so enumerating that
    # region would leave the peers' elements unwritten.  Which domain the leaf
    # iterates decides every offset below it, so it is settled before them.
    routed = routed or bool(
        _element_selected_chip_axes(source_abi, crossing, axes=axes)
    )
    iteration_abi = result_abi if routed else source_abi
    local_shape = _static_shape(iteration_abi, "local_capacity_shape")
    scalar_capacity = prod(local_shape, start=1) * lane_count
    physical_flat = (
        "boxing_offsets"
        if lane_count == 1
        else f"((boxing_offsets) // {lane_count})"
    )
    lane_coordinate = (
        None
        if lane_count == 1
        else f"((boxing_offsets) % {lane_count})"
    )
    local_coordinates = _unflattened_coordinates(local_shape, physical_flat)
    logical_coordinates = tuple(
        emit_logical_coordinate(iteration_abi, axis, local_coordinates)
        for axis in range(len(local_shape))
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(iteration_abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    remote: dict[str, object] = {}
    group_axes = axes
    partial_owner: str | None = None
    partial_owner_base: str | None = None
    if crossing:
        # The group's chip members live in peer instances of this pool, so they
        # are visited one peer at a time and only the remaining owners stay in
        # the in-instance owner vector.
        remote, group_axes, owner_offsets = _cross_chip_partial_source(
            source_abi, crossing, axes=axes, routed=routed,
            logical_coordinates=logical_coordinates,
            member_variable="boxing_partial_member",
        )
        remote["remote_local_base"] = emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        )
        if owner_offsets is not None:
            partial_owner_base, partial_owner = owner_offsets
    if routed:
        # The destination owns the iteration domain. Each logical element
        # selects its source shard; only partial axes form the reduction group.
        source_coordinates, source_owner = _compact_source_coordinates(
            source_abi, logical_coordinates
        )
        source_offset = emit_local_scalar_offset(
            source_abi, source_coordinates, lane_coordinate=lane_coordinate,
        )
        if partial_owner is None:
            # The element's own owner fixes every axis outside the group, and
            # the group's ordinal fixes the rest, so the two sum to the source
            # component. A remote peer keeps the same decomposition: the peer
            # only changes which instance of the pool it is read from.
            source_offset = f"(({source_owner}) * {owner_stride} + ({source_offset}))"
            partial_owner = _group_owner_expression_for_axes(
                source_abi, axes, "boxing_partial_member",
                preserved_coordinates=tuple("0" for _ in hierarchy),
            )
    else:
        source_offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate,
        )
        if partial_owner is None:
            partial_owner = _partial_group_owner_expression_for_axes(
                source_abi, axes, "boxing_partial_member"
            )
    if partial_owner_base is not None:
        # This offset varies with the destination value, so it belongs beside
        # its local element offset, on the load's value axis. The independent
        # partial_owner vector remains on its reduction axis.
        source_offset = f"(({partial_owner_base}) * {owner_stride} + ({source_offset}))"
    owner_count = prod((hierarchy[axis] for axis in group_axes), start=1)
    placement_owner_count = prod(hierarchy, start=1)
    value_tile = _bounded_vector_tile(
        raw["parameters"]["tile"], scalar_capacity, name="Partial Boxing tile"
    )
    # Share the implementation's scalar tile budget across value and owner
    # dimensions. Small local tensors use otherwise idle lanes to reduce
    # owners in parallel; wide tensors do not grow an unbounded 2-D tile.
    owner_tile = _bounded_vector_tile(
        int(raw["parameters"]["tile"]) // value_tile,
        owner_count,
        name="Partial Boxing owner tile",
    )
    return {
        "transition": transition,
        "reduction": True,
        **partial_reduction_context(
            str(partial.get("reduce_op")), str(source_abi["scalar_dtype"]),
        ),
        "source": emit_storage_pointer(
            source_abi, str(source["runtime_argument"])
        ),
        "result": _pointer(result),
        "capacity": scalar_capacity,
        "source_offset": source_offset,
        "result_offset": (
            emit_global_scalar_offset(
                result_abi, logical_coordinates, lane_coordinate=lane_coordinate,
            )
            if canonical_result else emit_local_scalar_offset(
                result_abi, local_coordinates, lane_coordinate=lane_coordinate,
            )
        ),
        "active": active,
        **remote,
        # Writer election follows the domain the leaf enumerates.  A
        # source-domain sweep assigns elements by the source's owner map, so
        # the source's replica axes name the redundant writers.  A routed leaf
        # enumerates the destination, so the destination's own map does: its
        # split axes each keep one writer per owner, including axes the
        # reduction folded away on the source side.
        "writer_active": (
            _reduced_destination_writer_active(
                result_abi if routed else source_abi
            )
            if canonical_result else "True"
        ),
        "partial_owner_count": owner_count,
        "partial_owner_tile": owner_tile,
        "placement_owner_count": placement_owner_count,
        "partial_owner": partial_owner,
        "owner_stride": owner_stride,
        "tile": value_tile,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
