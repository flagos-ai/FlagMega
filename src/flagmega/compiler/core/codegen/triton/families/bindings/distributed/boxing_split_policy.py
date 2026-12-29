# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton boxing split policy."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _unflattened_coordinates
from flagmega.compiler.core.codegen.triton.families.bindings.distributed.boxing_placement import (
    _serialized_fixed_dimension,
)
from flagmega.errors import CodegenError


def _invert_split_policy(
    coordinate: str,
    parent_extent: str,
    policy,
    hierarchy: tuple[int, ...],
) -> str:
    return _invert_split_axis(coordinate, parent_extent, policy, hierarchy)[0]


def _invert_split_axis(coordinate, parent_extent, policy, hierarchy):
    """Invert staged splits into a local coordinate and mesh coordinates."""
    if not isinstance(policy, Mapping):
        raise CodegenError("Serialized axis policy must be a mapping.")
    if str(policy.get("kind")) != "split":
        return coordinate, ()
    stages = policy.get("stages")
    if not isinstance(stages, (tuple, list)) or not stages:
        raise CodegenError("Serialized split policy requires stages.")
    local = coordinate
    extent = parent_extent
    owners = []
    for stage in stages:
        if not isinstance(stage, Mapping):
            raise CodegenError("Serialized split stage must be a mapping.")
        axes = tuple(int(value) for value in stage.get("hierarchy_axes", ()))
        if (
            not axes
            or any(axis < 0 or axis >= len(hierarchy) for axis in axes)
        ):
            raise CodegenError(
                "Operand split axes must belong to the placement."
            )
        count = prod(hierarchy[axis] for axis in axes)
        if count <= 0:
            raise CodegenError("Operand split owner count must be positive.")
        distribution = stage.get("distribution")
        if not isinstance(distribution, Mapping):
            raise CodegenError("Serialized split stage has no distribution.")
        kind = str(distribution.get("kind"))
        if kind == "contiguous":
            granularity = distribution.get("granularity")
            if granularity is not None:
                capacity = _serialized_fixed_dimension(granularity)
            else:
                try:
                    static_extent = int(extent)
                except (ValueError, TypeError):
                    # Tensor extents and the staged active-extent clamps are
                    # nonnegative. Express ceil division in that domain so
                    # both backends retain identical integer semantics.
                    capacity = f"((({extent}) + {count - 1}) // {count})"
                else:
                    if static_extent < 0:
                        raise CodegenError("Operand split extent must be nonnegative.")
                    capacity = str((static_extent + count - 1) // count)
            owner = f"(({local}) // ({capacity}))"
            local = f"(({local}) % ({capacity}))"
            extent = (
                f"tl.maximum(0, tl.minimum(({capacity}), "
                f"({extent}) - ({owner}) * ({capacity})))"
            )
        elif kind == "block_cyclic":
            block = int(distribution.get("block_size", 0))
            if block <= 0:
                raise CodegenError("Block-cyclic split requires a block size.")
            cycle = count * block
            owner = f"((({local}) // {block}) % {count})"
            local = f"((({local}) // {cycle}) * {block} + ({local}) % {block})"
            extent = (
                f"((({extent}) // {cycle}) * {block} + "
                f"tl.minimum(tl.maximum(({extent}) % {cycle} - "
                f"({owner}) * {block}, 0), {block}))"
            )
        else:
            raise CodegenError(f"Unsupported split distribution {kind!r}.")
        stage_coordinates = _unflattened_coordinates(
            tuple(hierarchy[axis] for axis in axes), owner
        )
        owners.extend(zip(axes, stage_coordinates, strict=True))
    return local, tuple(owners)
