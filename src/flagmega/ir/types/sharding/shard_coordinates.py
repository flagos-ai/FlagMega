# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shard coordinates."""

from __future__ import annotations

from collections.abc import Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.types.dim_expr import Dimension, ceil_div, dim, dim_clamp, dim_max, dim_min
from flagmega.ir.types.distributed_type import (
    BlockCyclicSplit,
    ContiguousSplit,
    SplitStage,
)
from flagmega.ir.types.sharding.local_shard_cost import (
    aggregate_active_elements as aggregate_active_elements,
)
from flagmega.ir.types.sharding.local_shard_cost import (
    chip_active_element_bounds as chip_active_element_bounds,
)
from flagmega.ir.types.sharding.local_shard_cost import (
    max_chip_active_elements as max_chip_active_elements,
)


def unravel_placement_index(
    linear_index: int,
    hierarchy: Sequence[int],
) -> tuple[int, ...]:
    """Convert a row-major placement owner id to mesh coordinates."""

    owner_count = 1
    for extent in hierarchy:
        owner_count *= int(extent)
    if isinstance(linear_index, bool) or not 0 <= int(linear_index) < owner_count:
        raise IRSchemaError(
            f"Placement owner index {linear_index} is outside [0, {owner_count})."
        )
    remaining = int(linear_index)
    result = [0] * len(hierarchy)
    for axis in range(len(hierarchy) - 1, -1, -1):
        result[axis] = remaining % int(hierarchy[axis])
        remaining //= int(hierarchy[axis])
    return tuple(result)


def _stage_shard_count(stage: SplitStage, hierarchy: Sequence[int]) -> int:
    result = 1
    for axis in stage.hierarchy_axes:
        result *= int(hierarchy[axis])
    return result


def _linear_stage_coordinate(
    stage: SplitStage,
    coordinates: tuple[Dimension, ...],
    hierarchy: Sequence[int],
) -> Dimension:
    result = dim(0)
    for axis in stage.hierarchy_axes:
        result = result * int(hierarchy[axis]) + coordinates[axis]
    return result.simplify()


def _local_capacity(
    parent_extent: Dimension,
    shard_count: int,
    stage: SplitStage,
) -> Dimension:
    distribution = stage.distribution
    if isinstance(distribution, ContiguousSplit):
        if distribution.granularity is not None:
            return distribution.granularity
        return ceil_div(parent_extent, shard_count)
    if isinstance(distribution, BlockCyclicSplit):
        block = distribution.block_size
        return (ceil_div(parent_extent, shard_count * block) * block).simplify()
    raise IRSchemaError(  # pragma: no cover - SplitDistribution is closed today.
        f"Unsupported split distribution {type(distribution).__name__}."
    )


def _active_extent(
    parent_extent: Dimension,
    local_capacity: Dimension,
    linear_shard_index: Dimension,
    shard_count: int,
    stage: SplitStage,
) -> Dimension:
    # Match nncase's IsUniformCapacity fast path.  Besides simplifying codegen,
    # this proves that every valid owner has the same active extent without
    # leaving a coordinate-dependent clamp in the serialized ABI.
    if (
        parent_extent.is_fixed
        and local_capacity.is_fixed
        and parent_extent.fixed_value % shard_count == 0
        and parent_extent.fixed_value // shard_count
        == local_capacity.fixed_value
    ):
        return local_capacity
    distribution = stage.distribution
    if isinstance(distribution, ContiguousSplit):
        return dim_max(
            0,
            dim_min(
                local_capacity,
                parent_extent - linear_shard_index * local_capacity,
            ),
        ).simplify()
    if isinstance(distribution, BlockCyclicSplit):
        block = distribution.block_size
        cycle = shard_count * block
        return (
            (parent_extent // cycle) * block
            + dim_clamp(
                parent_extent % cycle - linear_shard_index * block,
                0,
                block,
            )
        ).simplify()
    raise IRSchemaError(  # pragma: no cover - SplitDistribution is closed today.
        f"Unsupported split distribution {type(distribution).__name__}."
    )
