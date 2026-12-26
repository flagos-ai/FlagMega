# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed legality."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from flagmega.ir.types.dim_expr import dim

if TYPE_CHECKING:
    from flagmega.ir.core.model import DistributedType, IRType, TensorType

from flagmega.ir.types.distributed_type import SBP, Placement


def is_distributable(tensor: TensorType, policies: Sequence[SBP], placement: Placement) -> bool:
    from flagmega.ir.types.distributed_type import (
        BlockCyclicSplit,
        ContiguousSplit,
        SBPBroadCast,
        SBPPartial,
        SBPSplit,
    )

    if len(policies) != tensor.rank:
        return False
    split_axes: list[int] = []
    for tensor_axis, policy in enumerate(policies):
        dimension = tensor.shape[tensor_axis]
        if isinstance(policy, SBPSplit):
            split_axes.extend(policy.hierarchy_axes)
            divisor = 1
            for stage in policy.stages:
                distribution = stage.distribution
                if not dimension.is_fixed:
                    if isinstance(distribution, ContiguousSplit):
                        granularity = distribution.granularity
                        if granularity is None or not granularity.is_fixed or granularity.fixed_value <= 0:
                            return False
                    elif not (isinstance(distribution, BlockCyclicSplit)
                              and type(distribution.block_size) is int and distribution.block_size > 0):
                        return False
                for hierarchy_axis in stage.hierarchy_axes:
                    if hierarchy_axis >= placement.rank:
                        return False
                    if isinstance(distribution, ContiguousSplit):
                        divisor *= placement.hierarchy[hierarchy_axis]
            if dimension.is_fixed and dimension.fixed_value % divisor:
                return False
        elif ((not dimension.is_fixed and not isinstance(policy, SBPBroadCast))
              or (isinstance(policy, SBPPartial) and any(axis >= placement.rank for axis in policy.axes))):
            return False
    return len(split_axes) == len(set(split_axes))


def sharded_view_error(source_type: IRType, target_type: DistributedType) -> str | None:
    """Validate the semantic, zero-copy ``Distributed.ShardedView`` contract.

    The target names the same logical tensor. Same-placement views may narrow
    coordinates within an exact reduction component; local-mesh changes must
    preserve chip ownership and numerical policy. Physical realizability is
    proved separately by the target policy and actual buffer backing.
    """

    from flagmega.ir.core.model import DistributedType, TensorType
    from flagmega.ir.types.sharding.distributed_chip_views import chip_view_error, is_component_shard_subview
    from flagmega.ir.types.sharding.distributed_local_layout import _has_only_split_or_broadcast, _has_partial

    if not isinstance(target_type, DistributedType):
        return "ShardedView target must be a DistributedType."
    if isinstance(source_type, DistributedType):
        source_tensor = source_type.tensor
        if source_type.placement != target_type.placement:
            return chip_view_error(source_type, target_type)
        if _has_partial(source_type):
            if source_type != target_type and is_component_shard_subview(source_type, target_type):
                return None
            return "ShardedView source cannot contain a partial value."
        if not _has_only_split_or_broadcast(source_type):
            return "ShardedView source policies must contain only Split or Broadcast."
        if source_type == target_type:
            return "ShardedView source and target distributed types must differ."
    elif isinstance(source_type, TensorType):
        source_tensor = source_type
    else:
        return "ShardedView source must be a TensorType or DistributedType."
    if source_tensor != target_type.tensor:
        return "ShardedView cannot change the logical tensor type."
    if _has_partial(target_type):
        return "ShardedView target cannot contain a partial value."
    if not _has_only_split_or_broadcast(target_type):
        return "ShardedView target policies must contain only Split or Broadcast."
    if isinstance(source_type, DistributedType) and source_type.exclusive != target_type.exclusive:
        # E is a whole-value ownership transition. It remains a legal typed
        # view, while the realization policy supplies publication/barrier cost.
        return None
    return None


@lru_cache(maxsize=4096)
def is_local_shard_subview(
    source_type: DistributedType,
    target_type: DistributedType,
) -> bool:
    """Return whether each target owner shard is contained in its source shard.

    The structural nncase cases are handled without descriptor construction.
    FlagMega additionally proves contiguous split refinements using bounded
    symbolic owner coordinates.  The latter admits, for example, a ``y``
    shard as the block-local backing of the corresponding ``yx`` subshard,
    while sibling ownership and coarsening remain rejected.
    """

    from flagmega.ir.types.sharding.distributed_local_layout import _has_partial, local_shape

    if (
        source_type.tensor != target_type.tensor
        or source_type.placement != target_type.placement
        or _has_partial(source_type)
        or _has_partial(target_type)
        or len(source_type.axis_policies) != len(target_type.axis_policies)
    ):
        return False
    if source_type.exclusive != target_type.exclusive:
        return False
    structural = _structural_shard_containment(source_type, target_type)
    if structural is not None:
        return structural

    # Keep non-contiguous/block-cyclic mappings conservative.  A rectangular
    # local alias needs one dense parent-shard origin for every tensor axis.
    # Bounded coordinates make the interval proof valid for every placement
    # owner rather than for one sampled owner.
    from flagmega.ir.types.local_shard import (
        _local_capacity,
        _stage_shard_count,
        local_shard_descriptor,
        single_stage_owner_origins,
        uniform_contiguous_owner_regions,
    )

    source_uniform = uniform_contiguous_owner_regions(source_type)
    target_uniform = uniform_contiguous_owner_regions(target_type)
    if source_uniform is not None and target_uniform is not None:
        hierarchy = source_type.placement.hierarchy
        for (source_origin, source_extent), (target_origin, target_extent) in zip(
            source_uniform, target_uniform, strict=True
        ):
            if source_origin == target_origin and source_extent == target_extent:
                continue
            delta = tuple(target - source for source, target in zip(source_origin, target_origin, strict=True))
            minimum = sum(
                min(coefficient, 0) * (owners - 1) for coefficient, owners in zip(delta, hierarchy, strict=True)
            )
            maximum = sum(
                max(coefficient, 0) * (owners - 1) for coefficient, owners in zip(delta, hierarchy, strict=True)
            )
            if minimum < 0 or maximum > source_extent - target_extent:
                return False
        return True

    # Ragged tails change active sizes, not a single-stage shard's origin.
    # A negative minimum of the same relative-start expression used below
    # disproves its containment contract before constructing any tail clamps.
    source_origins = single_stage_owner_origins(source_type)
    target_origins = single_stage_owner_origins(target_type)
    if source_origins is not None and target_origins is not None:
        hierarchy = source_type.placement.hierarchy
        for source_origin, target_origin in zip(source_origins, target_origins, strict=True):
            minimum = sum(min(target - source, 0) * (owners - 1)
                          for source, target, owners in zip(source_origin, target_origin, hierarchy, strict=True))
            if minimum < 0:
                return False

    # The first stage's parent extent does not depend on owner coordinates.
    # Apply exactly LocalShardStageDescriptor.is_contiguous before constructing
    # symbolic active extents: a stage spanning multiple cyclic blocks already
    # rules out the rectangular region required by the existing proof. Later
    # stages still use the full descriptor, preserving staged tail semantics.
    if not _has_contiguous_parent_stages(source_type, target_type, _local_capacity, _stage_shard_count):
        return False

    # Containment requires the target shard to fit inside the source shard on
    # every tensor axis, so a strictly larger target capacity is already a
    # proof of non-containment.  Comparing the static capacities costs a shape
    # lookup, while the interval proof below runs a symbolic simplification per
    # axis: on a profiled graph this answers 25,147 of 39,827 calls
    # (63.1%), all of them negative, and never rejects a containment the
    # interval proof accepts.
    source_capacity = local_shape(source_type)
    target_capacity = local_shape(target_type)
    if len(source_capacity) == len(target_capacity) and _exceeds_shard_capacity(source_capacity, target_capacity):
        return False

    coordinates = tuple(
        dim(f"_owner_coord_{axis}", 0, extent - 1)
        for axis, extent in enumerate(source_type.placement.hierarchy)
    )
    source_shard = local_shard_descriptor(source_type, coordinates)
    target_shard = local_shard_descriptor(target_type, coordinates)

    source_region = source_shard.contiguous_region
    target_region = target_shard.contiguous_region
    if source_region is None or target_region is None:
        return False
    for source_offset, source_shape, target_offset, target_shape in zip(
        source_region.offset,
        source_region.shape,
        target_region.offset,
        target_region.shape, strict=True,
    ):
        relative_start = (target_offset - source_offset).simplify()
        remaining = (
            source_offset
            + source_shape
            - target_offset
            - target_shape
        ).simplify()
        if (
            relative_start.minimum is None
            or relative_start.minimum < 0
            or remaining.minimum is None
            or remaining.minimum < 0
        ):
            return False
    return True


def _exceeds_shard_capacity(source_capacity, target_capacity):
    for source_extent, target_extent in zip(source_capacity, target_capacity, strict=True):
        # ``fixed_value`` raises on a symbolic extent; the interval proof
        # below is the decider there, so probe ``is_fixed`` instead of
        # relying on a property-attribute fallback that never triggers.
        source_fixed = source_extent.fixed_value if source_extent.is_fixed else None
        target_fixed = target_extent.fixed_value if target_extent.is_fixed else None
        if source_fixed is None or target_fixed is None:
            # A symbolic extent is not decidable here; let the proof run.
            break
        if target_fixed > source_fixed:
            return True
    return False


def _structural_shard_containment(source_type, target_type):
    from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit
    from flagmega.ir.types.sharding.distributed_chip_views import _is_contiguous_split_refinement

    for source_policy, target_policy in zip(
        source_type.axis_policies,
        target_type.axis_policies, strict=True,
    ):
        if isinstance(source_policy, SBPBroadCast) and isinstance(
            target_policy, (SBPBroadCast, SBPSplit)
        ):
            continue
        if isinstance(source_policy, SBPSplit) and source_policy == target_policy:
            continue
        # A broadcast target owns the complete logical tensor on every
        # placement coordinate.  A genuine source split cannot contain that
        # region on every owner, so this is a proven coarsening rather than a
        # case that needs the considerably more expensive symbolic interval
        # construction below.  Returning False is also conservative for an
        # empty tensor or a split over unit mesh axes, where block-local
        # promotion has no useful storage benefit.
        if isinstance(source_policy, SBPSplit) and isinstance(
            target_policy, SBPBroadCast
        ):
            return False
        if (
            isinstance(source_policy, SBPSplit)
            and isinstance(target_policy, SBPSplit)
            and _is_contiguous_split_refinement(
                source_policy,
                target_policy,
                source_type.placement,
            )
        ):
            continue
        return None
    return True


def _has_contiguous_parent_stages(source_type, target_type, _local_capacity, _stage_shard_count):
    from flagmega.ir.types.distributed_type import BlockCyclicSplit, SBPSplit

    for value_type in (source_type, target_type):
        for extent, policy in zip(value_type.tensor.shape, value_type.axis_policies, strict=True):
            if isinstance(policy, SBPSplit) and policy.stages:
                stage = policy.stages[0]
                if isinstance(stage.distribution, BlockCyclicSplit):
                    capacity = _local_capacity(extent, _stage_shard_count(stage, value_type.placement.hierarchy), stage)
                    maximum = capacity.maximum
                    if maximum is None or maximum > stage.distribution.block_size:
                        return False
    return True
