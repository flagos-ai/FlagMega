# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing split."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_coordinates import (
    _REMOTE_PEER_VARIABLE,
    _cross_chip_remote_source,
    _device_rank_expression,
    _placement_abi,
    _source_owner_coordinates,
)
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import _linear_owner_expression
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_owner_base,
)
from flagmega.errors import CodegenError
from flagmega.ir import block_owner_axes, type_from_data


def _split_hierarchy_axes(distributed: Mapping[str, object]) -> set[int]:
    """Placement axes whose owners hold different elements of a value."""

    return {
        int(axis)
        for policy in distributed.get("axis_policies", ())
        if isinstance(policy, Mapping) and policy.get("kind") == "split"
        for stage in policy.get("stages", ())
        for axis in stage.get("hierarchy_axes", ())
    }


def _split_stage_map(
    distributed: Mapping[str, object],
) -> dict[int, tuple[int, object]]:
    """Map each split placement axis to its tensor axis and distribution."""

    result: dict[int, tuple[int, object]] = {}
    for tensor_axis, policy in enumerate(distributed.get("axis_policies", ())):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        for stage in policy.get("stages", ()):
            if not isinstance(stage, Mapping):
                continue
            distribution = stage.get("distribution")
            key = (
                None
                if not isinstance(distribution, Mapping)
                else tuple(sorted(distribution.items(), key=lambda item: item[0]))
            )
            for axis in stage.get("hierarchy_axes", ()):
                result[int(axis)] = (tensor_axis, key)
    return result


def _relayouts_destination_owners(
    source_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
) -> bool:
    """Whether the destination's split owner map differs from the source's.

    A block axis the destination splits names one writer per owner: that owner
    holds those elements and every later reader addresses them through the same
    map.  A source-domain sweep instead assigns elements to blocks by the
    *source's* map, so on such an axis it elects the wrong writer -- either a
    block that owned those elements before the relayout, or (when the axis is
    in the reduction group) a single elected block standing in for owners the
    destination still distinguishes.  Both leave each block reading elements a
    peer wrote, while the hazard analysis reads the declared destination type,
    sees one consistent owner map, and proves a block-local hazard that needs
    no chip rendezvous.

    An axis the destination leaves broadcast is not affected: every owner there
    holds every element, so the elected writer is a valid one.
    """

    source_distribution = source_abi.get("distributed_type")
    result_distribution = result_abi.get("distributed_type")
    if not isinstance(source_distribution, Mapping) or not isinstance(
        result_distribution, Mapping
    ):
        return False
    if source_distribution.get("placement") != result_distribution.get("placement"):
        return False
    try:
        hierarchy, levels = _placement_abi(source_abi)
    except CodegenError:
        return False
    source_stages = _split_stage_map(source_distribution)
    result_stages = _split_stage_map(result_distribution)
    return any(
        axis in result_stages and source_stages.get(axis) != result_stages[axis]
        for axis in range(len(hierarchy))
        if levels[axis] == "b" and hierarchy[axis] > 1
    )


def _cross_chip_boxing_source(
    source_abi: Mapping[str, object],
    crossing: tuple[int, ...],
    *,
    mode: str,
    logical_coordinates,
    lane_coordinate: str | None,
) -> dict[str, object]:
    """Remote-read descriptor and source offset for a non-reduction leaf."""

    if mode not in {"gather", "canonical_copy"}:
        raise CodegenError(
            "A Boxing leaf that reads peer chips must iterate its destination "
            f"domain, but mode {mode!r} iterates its source."
        )
    storage_kind = str(source_abi.get("storage_kind"))
    if storage_kind not in {
        "canonical_global", "compact_local", "compact_per_owner", "compact_per_chip",
    }:
        raise CodegenError(
            "A cross-chip Boxing source has unsupported storage kind "
            f"{storage_kind!r}."
        )
    local_coordinates, owner_coordinates, hierarchy = _source_owner_coordinates(
        source_abi, logical_coordinates
    )
    if str(source_abi.get("coordinate_space")) == "canonical_global":
        # Canonical storage keeps every logical element at the same offset on
        # every chip, so the peer's instance needs no coordinate inversion.
        offset = emit_global_scalar_offset(
            source_abi, logical_coordinates, lane_coordinate=lane_coordinate
        )
    else:
        offset = emit_local_scalar_offset(
            source_abi, local_coordinates, lane_coordinate=lane_coordinate,
            shard_coordinates=owner_coordinates,
        )
        if storage_kind in {"compact_per_owner", "compact_per_chip"}:
            if storage_kind == "compact_per_chip":
                storage_type = type_from_data(
                    source_abi.get("distributed_backing_type") or source_abi["distributed_type"]
                )
                axes = block_owner_axes(storage_type)
                owner = (_linear_owner_expression(
                    [owner_coordinates[axis] for axis in axes],
                    tuple(hierarchy[axis] for axis in axes),
                ) if axes else "0")
            else:
                owner = _linear_owner_expression(owner_coordinates, hierarchy)
            # The peer pointer addresses the table base. Select the physical
            # component belonging to this element before its dense local offset.
            base = emit_owner_base(source_abi, "0", owner_index=owner)
            offset = f"({base} + ({offset}))"
    _, levels = _placement_abi(source_abi)
    rank, extent = _device_rank_expression(hierarchy, levels, owner_coordinates)
    return {
        "remote_source_offset": offset,
        # Each element selects its own source chip, so the peer loop visits
        # every chip and a mask keeps the elements this iteration owns.
        "remote_owner": rank,
        **_cross_chip_remote_source(
            source_abi, crossing,
            peer_expression=_REMOTE_PEER_VARIABLE, peer_count=extent,
        ),
    }
