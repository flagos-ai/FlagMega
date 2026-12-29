# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing placement."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.core.codegen.triton.families.bindings.common import _mesh_coordinates
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_groups import (
    _mesh_group_member_expression_for_axes,
)
from flagmega.errors import CodegenError


def _has_partial(abi: Mapping[str, object]) -> bool:
    distributed = abi.get("distributed_type")
    return isinstance(distributed, Mapping) and distributed.get("partial") is not None


def _chip_local_owner_group(abi: Mapping[str, object], owner_count: int) -> tuple[str, int]:
    """Dense CTA ordinal in one device's allocation, not the logical mesh.

    Removing c/d coordinates explicitly also handles interleaved rank and
    block axes. A modulo of the flattened logical owner is not equivalent.
    Callers must establish that their reduction does not span device ranks.
    """
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        return "shard_index", owner_count
    placement = distributed.get("placement", {})
    hierarchy = tuple(int(value) for value in placement.get("hierarchy", ()))
    levels = str(placement.get("hierarchy_levels", "")) or "b" * len(hierarchy)
    if len(levels) != len(hierarchy):
        raise CodegenError("Chip-local owner group has inconsistent placement levels.")
    axes = tuple(axis for axis, level in enumerate(levels) if level not in {"c", "d"})
    if not axes:
        return "0", 1
    return _mesh_group_member_expression_for_axes(abi, axes)


def _serialized_fixed_dimension(value) -> str:
    if isinstance(value, Mapping) and value.get("kind") == "fixed":
        fixed = int(value.get("value", 0))
    elif isinstance(value, int) and not isinstance(value, bool):
        fixed = value
    else:
        raise CodegenError(
            "Triton contiguous granularity must be statically fixed."
        )
    if fixed <= 0:
        raise CodegenError("Triton split granularity must be positive.")
    return str(fixed)


def _mesh_rank(abi: Mapping[str, object]) -> int:
    distributed = abi.get("distributed_type")
    if not isinstance(distributed, Mapping):
        raise CodegenError("Distributed buffer has no DistributedType ABI.")
    placement = distributed.get("placement")
    if not isinstance(placement, Mapping):
        raise CodegenError("Distributed buffer has no placement ABI.")
    hierarchy = placement.get("hierarchy")
    if not isinstance(hierarchy, (tuple, list)) or not hierarchy:
        raise CodegenError("Distributed buffer placement is empty.")
    return len(hierarchy)


def _mesh_coordinate(axis: int, rank: int) -> str:
    coordinates = _mesh_coordinates(rank)
    if axis < 0 or axis >= rank:
        raise CodegenError("Hierarchy axis is outside its placement.")
    return coordinates[axis]
