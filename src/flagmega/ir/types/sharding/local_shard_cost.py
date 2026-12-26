# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local shard cost."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from itertools import product
from math import prod

from flagmega.ir.core.model import DistributedType, tensor_type
from flagmega.ir.types.dim_cost import shape_cost_bindings
from flagmega.ir.types.dim_expr import Dimension, evaluate_dim
from flagmega.ir.types.distributed_type import (
    Placement,
    SBPSplit,
)


def _active_cost_point(distributed_type, dim_bindings):
    shape = distributed_type.tensor.shape
    if any(extent.minimum is None or extent.maximum is None for extent in shape):
        return None
    return tuple(sorted(shape_cost_bindings(shape, dim_bindings).items()))


def _active_at(extent, bindings):
    return extent.fixed_value if extent.is_fixed else evaluate_dim(extent, bindings)


def aggregate_active_elements(
    distributed_type: DistributedType, *, dim_bindings: Mapping[str, int] | None = None,
) -> int | None:
    """Count active tensor elements across executing owners, including replicas.

    Split policies use disjoint mesh axes, so their active-domain sums factor.
    This avoids enumerating the full mesh for every search candidate and keeps
    staged tails on the same descriptor contract used by code generation.
    Vector lanes remain part of the element dtype, not this element count.
    """
    point = _active_cost_point(distributed_type, dim_bindings)
    if point is None:
        return None
    bindings = dict(point)
    placement = distributed_type.placement
    remaining = set(range(placement.rank))
    count = 1
    for extent, policy in zip(distributed_type.tensor.shape, distributed_type.axis_policies, strict=True):
        if isinstance(policy, SBPSplit):
            count *= _split_active_element_sum(extent, policy, placement, point if not extent.is_fixed else ())
            remaining.difference_update(policy.hierarchy_axes)
        else:
            count *= _active_at(extent, bindings)
    if distributed_type.exclusive is not None:
        remaining.difference_update(distributed_type.exclusive.axes)
    return count * prod(placement.hierarchy[axis] for axis in remaining)


def max_chip_active_elements(
    distributed_type: DistributedType, *, dim_bindings: Mapping[str, int] | None = None,
) -> int | None:
    """Sum executing block traffic per chip, then take the busiest chip.

    Keep chip coordinates fixed while summing each split dimension's block
    owners. Taking the maximum only after multiplying dimensions preserves
    correlated ragged tails; dividing total mesh traffic by chip count would
    incorrectly average away an imbalanced chip. Vector lanes belong to dtype.
    """
    point = _active_cost_point(distributed_type, dim_bindings)
    return None if point is None else _max_chip_active_elements(distributed_type, point)


@lru_cache(maxsize=4096)
def _max_chip_active_elements(distributed_type, point):
    bindings = dict(point)
    placement = distributed_type.placement
    block_axes = {axis for axis in range(placement.rank) if placement.is_physical_block_axis(axis)}
    remaining = set(block_axes)
    split_chip_axes = set()
    splits = []
    base = 1
    for extent, policy in zip(distributed_type.tensor.shape, distributed_type.axis_policies, strict=True):
        if isinstance(policy, SBPSplit):
            splits.append((extent, policy))
            remaining.difference_update(policy.hierarchy_axes)
            split_chip_axes.update(set(policy.hierarchy_axes) - block_axes)
        else:
            base *= _active_at(extent, bindings)
    if distributed_type.exclusive is not None:
        remaining.difference_update(distributed_type.exclusive.axes)
    base *= prod(placement.hierarchy[axis] for axis in remaining)
    # Broadcast chip axes contribute replicas on other chips, not traffic on
    # this chip. Exclusive types are fully broadcast, so their selected chip
    # coordinate does not change this maximum either.
    chips = product(*(range(size) if axis in split_chip_axes else (0,)
                      for axis, size in enumerate(placement.hierarchy)))
    return max(
        base * prod(
            _split_active_element_sum_on_chip(extent, policy, placement, chip, point if not extent.is_fixed else ())
            for extent, policy in splits
        )
        for chip in chips
    )


def chip_active_element_bounds(
    distributed_type: DistributedType, *, dim_bindings: Mapping[str, int] | None = None,
) -> tuple[int, int] | None:
    """Return the smallest and largest chip shard sizes in tensor elements.

    Block shards on a chip contribute their active extents. Block broadcasts
    share the same data. Vector lanes are included in the dtype.
    """
    point = _active_cost_point(distributed_type, dim_bindings)
    return None if point is None else _chip_active_element_bounds(distributed_type, point)


@lru_cache(maxsize=4096)
def _chip_active_element_bounds(distributed_type, point):
    bindings = dict(point)
    placement = distributed_type.placement
    smallest = largest = 1
    for extent, policy in zip(distributed_type.tensor.shape, distributed_type.axis_policies, strict=True):
        if not isinstance(policy, SBPSplit):
            elements = _active_at(extent, bindings)
            smallest *= elements
            largest *= elements
            continue
        chip_axes = {axis for axis in policy.hierarchy_axes if not placement.is_physical_block_axis(axis)}
        chips = product(*(range(size) if axis in chip_axes else (0,)
                          for axis, size in enumerate(placement.hierarchy)))
        active = tuple(
            _split_active_element_sum_on_chip(extent, policy, placement, chip, point if not extent.is_fixed else ())
            for chip in chips
        )
        # Split policies on distinct tensor dimensions use disjoint mesh axes.
        smallest *= min(active)
        largest *= max(active)
    return smallest, largest


@lru_cache(maxsize=4096)
def _split_active_element_sum_on_chip(
    extent: Dimension, policy: SBPSplit, placement: Placement, chip: tuple[int, ...], point,
) -> int:
    from flagmega.ir.types.local_shard import local_shard_descriptor

    axis_type = DistributedType(tensor_type("int32", (extent,)), (policy,), placement)
    owners = product(*(range(size) if axis in policy.hierarchy_axes and placement.is_physical_block_axis(axis)
                       else (chip[axis],) for axis, size in enumerate(placement.hierarchy)))
    bindings = dict(point)
    return sum(_active_at(local_shard_descriptor(axis_type, owner).active_shape[0], bindings) for owner in owners)


@lru_cache(maxsize=4096)
def _split_active_element_sum(extent: Dimension, policy: SBPSplit, placement: Placement, point) -> int:
    from flagmega.ir.types.local_shard import local_shard_descriptor

    axis_type = DistributedType(tensor_type("int32", (extent,)), (policy,), placement)
    ranges = tuple(range(size) if axis in policy.hierarchy_axes else (0,)
                   for axis, size in enumerate(placement.hierarchy))
    bindings = dict(point)
    return sum(_active_at(local_shard_descriptor(axis_type, owner).active_shape[0], bindings)
               for owner in product(*ranges))
