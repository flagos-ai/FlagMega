# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing unique writer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _mesh_coordinates, _static_shape
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import _mesh_coordinate
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_split_policy import _invert_split_policy
from flagmega.compiler.core.codegen.triton.layout.physical_access import (
    emit_global_scalar_offset,
    emit_local_scalar_offset,
)
from flagmega.errors import CodegenError


def _distributed_unique_writer_active(
    abi: Mapping[str, object], *, writer_ordinal: int = 0,
    allow_redundant_axes: tuple[int, ...] = (),
) -> str:
    """Elect one writer among the axes that hold redundant copies of a value.

    ``allow_redundant_axes`` names axes whose owners all publish the same value
    and may therefore write it concurrently.
    """

    if writer_ordinal < 0:
        raise CodegenError("Distributed writer ordinal must be non-negative.")
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "True"
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Canonical distributed buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Triton canonical writer placement is empty.")
    used: set[int] = set()
    for policy in distributed.get("axis_policies", ()):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        stages = policy.get("stages")
        if not isinstance(stages, (tuple, list)) or not stages:
            raise CodegenError(
                "Serialized split policy requires a non-empty stages sequence."
            )
        for stage in stages:
            if not isinstance(stage, Mapping):
                raise CodegenError("Serialized split stage must be a mapping.")
            axes = stage.get("hierarchy_axes")
            if not isinstance(axes, (tuple, list)) or not axes:
                raise CodegenError(
                    "Serialized split stage requires hierarchy_axes."
                )
            for value in axes:
                axis = int(value)
                if axis < 0 or axis >= len(hierarchy):
                    raise CodegenError(
                        "Serialized split stage hierarchy axis is outside its placement."
                    )
                used.add(axis)
    allowed = set(int(axis) for axis in allow_redundant_axes)
    if any(axis < 0 or axis >= len(hierarchy) for axis in allowed) or allowed & used:
        raise CodegenError(
            "Allowed redundant writer axes must be unused placement axes."
        )
    unused_axes = [
        axis
        for axis in range(len(hierarchy))
        if axis not in used and axis not in allowed
    ]
    redundant_owner_count = prod(hierarchy[axis] for axis in unused_axes)
    ordinal = writer_ordinal % redundant_owner_count
    selected_coordinates: dict[int, int] = {}
    for axis in reversed(unused_axes):
        selected_coordinates[axis] = ordinal % hierarchy[axis]
        ordinal //= hierarchy[axis]
    # A constant coordinate on a redundant axis makes every value's owner set
    # contain the mesh's low corner, so values that split *different* axes of
    # one mesh elect intersecting owners: a value split on the last axis takes
    # row 0 while a value split on the first takes column 0, and both claim
    # block 0.  Each role still has exactly one writer per shard, so this is a
    # work-placement defect rather than a store-ownership one, but it
    # concentrates several roles onto one block while peers of the same launch
    # own nothing and idle.
    #
    # Offsetting the elected coordinate by the value's own split ordinal keeps
    # one owner per shard and the same owner count while walking that owner
    # across the redundant axis.  The walk alone is not enough: two values whose
    # split and redundant axes are swapped would walk the *same* diagonal and
    # collide along all of it.  Biasing each walk by the value's own split
    # orientation separates them.  Both terms are rendered mesh-coordinate
    # expressions over the value's own ABI, so this needs no knowledge of the
    # other values in the call and changes no address derivation.
    split_axes = sorted(used)
    orientation_bias = (split_axes[0] + 1) if split_axes else 0
    conditions = []
    for axis in unused_axes:
        coordinate = _mesh_coordinate(axis, len(hierarchy))
        extent = hierarchy[axis]
        selected = (selected_coordinates[axis] + orientation_bias) % extent
        if extent <= 1 or not split_axes:
            conditions.append(f"({coordinate} == {selected_coordinates[axis]})")
            continue
        offset = _distributed_split_ordinal(hierarchy, split_axes)
        conditions.append(
            f"({coordinate} == ({selected} + {offset}) % {extent})"
        )
    return " & ".join(conditions) if conditions else "True"


def _distributed_split_ordinal(
    hierarchy: tuple[int, ...], split_axes: Sequence[int]
) -> str:
    """Render the row-major ordinal of a value's own split coordinates.

    This is the shard identity the value is elected *for*.  Using it to offset
    the elected coordinate on a redundant axis spreads one value's owners
    across that axis instead of pinning all of them to one coordinate.
    """

    coordinates = _mesh_coordinates(len(hierarchy))
    expression = coordinates[split_axes[0]]
    for axis in split_axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + {coordinates[axis]})"
    return expression


def _distributed_unique_writer_index(
    abi: Mapping[str, object],
    *, allow_redundant_axes: tuple[int, ...] = (),
) -> tuple[str, int]:
    """Return the compact ordinal and count of unique distributed writers.

    Split hierarchy axes identify distinct logical shards.  Broadcast axes are
    redundant physical owners and are fixed by
    :func:`_distributed_unique_writer_active`.  Compacting the former axes
    gives collective workspaces one entry per value shard rather than one
    sparse entry per placement owner.  This is the Python equivalent of
    nncase's owner-local statistics layout and is independent of mesh rank or
    concrete extents.
    """

    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "0", 1
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Distributed writer index has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Distributed writer index placement is empty.")
    used: set[int] = set()
    for policy in distributed.get("axis_policies", ()):
        if not isinstance(policy, Mapping) or policy.get("kind") != "split":
            continue
        stages = policy.get("stages")
        if not isinstance(stages, (tuple, list)) or not stages:
            raise CodegenError(
                "Serialized split policy requires a non-empty stages sequence."
            )
        for stage in stages:
            if not isinstance(stage, Mapping):
                raise CodegenError("Serialized split stage must be a mapping.")
            axes = stage.get("hierarchy_axes")
            if not isinstance(axes, (tuple, list)) or not axes:
                raise CodegenError(
                    "Serialized split stage requires hierarchy_axes."
                )
            for value in axes:
                axis = int(value)
                if axis < 0 or axis >= len(hierarchy):
                    raise CodegenError(
                        "Serialized split stage hierarchy axis is outside its placement."
                    )
                used.add(axis)
    allowed = set(allow_redundant_axes)
    if any(axis < 0 or axis >= len(hierarchy) for axis in allowed) or allowed & used:
        raise CodegenError(
            "Allowed redundant writer axes must be unused placement axes."
        )
    ordered_axes = tuple(sorted(used | allowed))
    if not ordered_axes:
        return "0", 1
    coordinates = _mesh_coordinates(len(hierarchy))
    expression = f"({coordinates[ordered_axes[0]]})"
    count = hierarchy[ordered_axes[0]]
    for axis in ordered_axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + ({coordinates[axis]}))"
        count *= hierarchy[axis]
    return expression, count


def _owner_local_operand_offset(abi, coordinates, lane=None):
    """Address a proven owner-local global coordinate in either storage ABI."""
    if str(abi.get("coordinate_space")) == "canonical_global":
        return emit_global_scalar_offset(abi, coordinates, lane_coordinate=lane)
    distributed = abi.get("distributed_type")
    if isinstance(distributed, Mapping):
        hierarchy = tuple(distributed["placement"]["hierarchy"])
        coordinates = tuple(_invert_split_policy(
            str(coordinate), str(extent), policy, hierarchy,
        ) for coordinate, extent, policy in zip(
            coordinates, _static_shape(abi, "logical_shape"),
            distributed["axis_policies"], strict=True,
        ))
    return emit_local_scalar_offset(abi, coordinates, lane_coordinate=lane)
