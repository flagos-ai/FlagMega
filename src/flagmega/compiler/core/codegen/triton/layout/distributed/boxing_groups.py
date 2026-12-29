# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing groups."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _mesh_coordinates
from flagmega.errors import CodegenError


def _single_partial_hierarchy_axis(abi: Mapping[str, object]) -> int:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Partial-state buffer has no DistributedType ABI.")
    partial = distributed.get("partial")
    if not isinstance(partial, Mapping):
        raise CodegenError("Partial-state buffer has no partial SBP contract.")
    axes = tuple(int(value) for value in partial.get("axes", ()))
    if len(axes) != 1:
        raise CodegenError(
            "Paged attention requires exactly one partial hierarchy axis."
        )
    return axes[0]


def _partial_group_owner_expression(
    abi: Mapping[str, object], member: str
) -> str:
    distributed = abi["distributed_type"]
    assert isinstance(distributed, Mapping)
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial-state buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Partial-state buffer placement is empty.")
    axis = _single_partial_hierarchy_axis(abi)
    if axis >= len(hierarchy):
        raise CodegenError("Partial hierarchy axis is outside its placement.")
    coordinates = list(_mesh_coordinates(len(hierarchy)))
    coordinates[axis] = member
    if len(hierarchy) == 2:
        if axis == 0:
            return f"(({member}) * {hierarchy[1]} + (shard_x))"
        return f"(shard_y * {hierarchy[1]} + ({member}))"
    return _linear_owner_expression(coordinates, hierarchy)


def _partial_group_owner_expression_for_axes(
    abi: Mapping[str, object],
    axes: tuple[int, ...],
    member: str,
) -> str:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Partial buffer has no DistributedType ABI.")
    partial = distributed.get("partial")
    actual_axes = (
        ()
        if not isinstance(partial, Mapping)
        else tuple(int(value) for value in partial.get("axes", ()))
    )
    if actual_axes != axes:
        raise CodegenError(
            "Partial buffer axes disagree with the selected collective contract."
        )
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Partial buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not hierarchy:
        raise CodegenError("Partial-group owner placement is empty.")
    if (
        not axes
        or tuple(sorted(set(axes))) != axes
        or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
    ):
        raise CodegenError(
            "Partial-group owner axes must be sorted, unique, and inside the placement."
        )
    return _group_owner_expression_for_axes(abi, axes, member)


def _group_owner_expression_for_axes(
    abi: Mapping[str, object],
    axes: tuple[int, ...],
    member: str,
    *,
    preserved_coordinates: tuple[str, ...] | None = None,
    allow_empty: bool = False,
) -> str:
    """Map a dense group member to a placement owner, preserving other axes.

    With ``allow_empty`` the reduction group may span no axes (every placement
    axis preserved): the member is unused and the expression resolves to this
    CTA's own owner, so the degenerate one-element reduction reads its own
    partial.
    """

    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Owner group buffer has no DistributedType ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Owner group buffer has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if not axes:
        if not allow_empty:
            raise CodegenError(
                "Owner group axes must be sorted, unique, and inside the placement."
            )
        # No axis is reduced (all preserved): the one-element reduction group
        # reads this CTA's own partial. Broadcast the constant self-owner over
        # the (masked) reduction lane so the gather load keeps a block pointer
        # that matches its block mask -- every lane resolves to the same valid
        # self address and only lane 0 survives the mask.
        self_owner = _linear_owner_expression(
            list(preserved_coordinates or _mesh_coordinates(len(hierarchy))),
            hierarchy,
        )
        return f"({self_owner} + 0 * ({member}))"
    if tuple(sorted(set(axes))) != axes or any(
        axis < 0 or axis >= len(hierarchy) for axis in axes
    ):
        raise CodegenError(
            "Owner group axes must be sorted, unique, and inside the placement."
        )
    if axes == tuple(range(len(hierarchy))):
        return f"({member})"
    if len(hierarchy) == 2 and preserved_coordinates is None:
        if axes == (0,):
            return f"(({member}) * {hierarchy[1]} + shard_x)"
        if axes == (1,):
            return f"(shard_y * {hierarchy[1]} + ({member}))"
    coordinates = list(
        _mesh_coordinates(len(hierarchy))
        if preserved_coordinates is None else preserved_coordinates
    )
    remaining = f"({member})"
    for position, axis in enumerate(reversed(axes)):
        extent = hierarchy[axis]
        is_most_major = position == len(axes) - 1
        coordinates[axis] = (
            remaining if is_most_major else f"(({remaining}) % {extent})"
        )
        if not is_most_major:
            remaining = f"(({remaining}) // {extent})"
    return _linear_owner_expression(coordinates, hierarchy)


def _mesh_group_member_expression_for_axes(
    abi: Mapping[str, object], axes: tuple[int, ...]
) -> tuple[str, int]:
    """Return this CTA's dense ordinal within selected placement axes."""

    distributed = abi.get("distributed_type")
    placement = (
        None if not isinstance(distributed, Mapping) else distributed.get("placement")
    )
    if not isinstance(placement, Mapping):
        raise CodegenError("Mesh group member has no placement ABI.")
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    if (
        not axes
        or tuple(sorted(set(axes))) != axes
        or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
    ):
        raise CodegenError(
            "Mesh group axes must be sorted, unique, and inside the placement."
        )
    count = prod((hierarchy[axis] for axis in axes), start=1)
    if axes == tuple(range(len(hierarchy))):
        return "(shard_index)", count
    coordinates = _mesh_coordinates(len(hierarchy))
    expression = f"({coordinates[axes[0]]})"
    for axis in axes[1:]:
        expression = f"({expression} * {hierarchy[axis]} + {coordinates[axis]})"
    return expression, count


def _linear_owner_expression(
    coordinates: list[str], hierarchy: tuple[int, ...]
) -> str:
    if len(coordinates) != len(hierarchy) or not hierarchy:
        raise CodegenError("Owner coordinates do not match the placement hierarchy.")
    if len(hierarchy) == 1:
        return f"({coordinates[0]})"
    expression = f"({coordinates[0]})"
    for coordinate, extent in zip(coordinates[1:], hierarchy[1:], strict=True):
        expression = f"({expression} * {extent} + ({coordinate}))"
    return expression
