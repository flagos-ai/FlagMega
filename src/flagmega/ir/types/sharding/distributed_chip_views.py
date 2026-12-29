# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed chip views."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from math import prod
from typing import TYPE_CHECKING

from flagmega.errors import IRSchemaError

if TYPE_CHECKING:
    from flagmega.ir.core.model import DistributedType, IRType

from flagmega.ir.types.distributed_type import SBP, Placement, SBPSplit


def boxing_crossing_chip_axes(
    source_type: IRType,
    target_type: IRType,
) -> tuple[int, ...]:
    """Chip-level placement axes whose peer instances a boxing has to read.

    Every chip owns a private instance of a distributed buffer, so a boxing can
    only run chip-locally when each chip's target region is contained in the
    same chip's source region.  A ``c``/``d`` axis that distinguishes source
    owners breaks that containment unless the target distinguishes the same
    owners the same way.  Block axes are projected away first: their owners all
    share one chip instance, so a policy that only differs per block never
    forces a remote read.

    The result is conservative by construction: an axis is omitted only when
    containment is proven, so an unexpressible projection reports a crossing.
    """

    from flagmega.ir.core.model import DistributedType as DistributedTypeImpl
    from flagmega.ir.types.sharding.distributed_legality import is_local_shard_subview

    if not isinstance(source_type, DistributedTypeImpl):
        # A plain tensor is materialized whole on every chip.
        return ()
    placement = source_type.placement
    chip_axes = tuple(
        axis
        for axis, level in enumerate(placement.hierarchy_levels)
        if level in {"c", "d"} and placement.hierarchy[axis] > 1
    )
    if not chip_axes:
        return ()
    if (isinstance(target_type, DistributedTypeImpl)
            and target_type.placement != placement
            and chip_view_error(source_type, target_type) is None):
        return ()
    target = (
        target_type
        if isinstance(target_type, DistributedTypeImpl)
        and target_type.placement == placement
        else None
    )
    source_partial = _partial_owner_axes(source_type)
    target_partial = set() if target is None else _partial_owner_axes(target)
    source_split_axes = _split_owner_axes(source_type)
    source_exclusive = set(
        () if source_type.exclusive is None else source_type.exclusive.axes
    )
    projected_source = _chip_projected_type(source_type)
    projected_target = None if target is None else _chip_projected_type(target)
    chip_local_region = (
        projected_source is not None
        and projected_target is not None
        and (
            projected_source == projected_target
            or is_local_shard_subview(projected_source, projected_target)
        )
    )
    crossing = []
    for axis in chip_axes:
        if axis in source_partial:
            # The value is only complete once this axis' owners are reduced, so
            # it stays chip-local exactly when the target keeps it partial.
            if axis not in target_partial:
                crossing.append(axis)
            continue
        if axis in source_exclusive:
            if source_type.exclusive != (None if target is None else target.exclusive):
                crossing.append(axis)
            continue
        if axis not in source_split_axes:
            # Replicated over this axis: the local instance already holds it.
            continue
        if not chip_local_region:
            crossing.append(axis)
    return tuple(crossing)


def boxing_reads_peer_chips(source_type: IRType, target_type: IRType) -> bool:
    return bool(boxing_crossing_chip_axes(source_type, target_type))


def _partial_owner_axes(value: DistributedType) -> set[int]:
    from flagmega.ir.types.distributed_type import SBPPartial

    axes = set(() if value.partial is None else value.partial.axes)
    for policy in value.axis_policies:
        if isinstance(policy, SBPPartial):
            axes.update(policy.axes)
    return axes


def _split_owner_axes(value: DistributedType) -> set[int]:
    from flagmega.ir.types.distributed_type import SBPSplit

    axes: set[int] = set()
    for policy in value.axis_policies:
        if isinstance(policy, SBPSplit):
            axes.update(policy.hierarchy_axes)
    return axes


def _chip_projected_type(value: DistributedType) -> DistributedType | None:
    """Collapse block axes so the type describes one whole chip region.

    Returns ``None`` when the collapse is not expressible; callers must read
    that as "containment not proven" rather than as a chip-local proof.
    """

    from flagmega.ir.core.model import DistributedType as DistributedTypeImpl
    from flagmega.ir.types.distributed_type import Placement, SBPBroadCast, SBPSplit

    if value.partial is not None or value.exclusive is not None:
        return None
    placement = value.placement
    block_axes = {
        axis for axis, level in enumerate(placement.hierarchy_levels) if level == "b"
    }
    if not block_axes:
        return value
    policies = []
    for policy in value.axis_policies:
        if isinstance(policy, SBPBroadCast):
            policies.append(policy)
            continue
        if not isinstance(policy, SBPSplit):
            return None
        projected = _chip_projected_split(policy, placement, block_axes)
        if projected is None:
            return None
        policies.append(projected)
    hierarchy = tuple(
        1 if axis in block_axes else extent
        for axis, extent in enumerate(placement.hierarchy)
    )
    try:
        return DistributedTypeImpl(
            value.tensor,
            tuple(policies),
            Placement(hierarchy, placement.name, placement.hierarchy_levels),
        )
    except IRSchemaError:
        return None


@lru_cache(maxsize=4096)
def chip_data_type(value: IRType) -> IRType | None:
    """Data available after local publication, with block axes removed.

    This is an ownership/coordinate proof, not permission to alias private
    memory. Block P/E needs reduction/publication before projection; device
    P/E stays explicit. Vector payloads and chip split granularity are kept.
    """
    from flagmega.ir.core.model import DistributedType as Dist
    from flagmega.ir.core.model import TupleType
    from flagmega.ir.types.distributed_type import SBP, Placement, SBPBroadCast, SBPSplit, SplitStage
    if isinstance(value, TupleType):
        fields = tuple(chip_data_type(field) for field in value.fields)
        return None if any(field is None for field in fields) else TupleType(fields, value.is_variadic)
    if not isinstance(value, Dist):
        return value
    placement = value.placement
    blocks = {i for i, level in enumerate(placement.hierarchy_levels) if level == 'b'}
    retained = tuple(i for i in range(placement.rank) if i not in blocks)
    mapping = {old: new for new, old in enumerate(retained)}
    if (value.partial is not None and blocks.intersection(value.partial.axes)
            or value.exclusive is not None and blocks.intersection(value.exclusive.axes)):
        return None
    policies = []
    for policy in value.axis_policies:
        if isinstance(policy, SBPBroadCast):
            policies.append(policy)
        elif isinstance(policy, SBPSplit):
            projected = _chip_projected_split(policy, placement, blocks)
            if projected is None:
                return None
            policies.append(SBP.split(*(SplitStage(tuple(mapping[i] for i in stage.hierarchy_axes),
                                                   stage.distribution) for stage in projected.stages))
                            if isinstance(projected, SBPSplit) else projected)
        else:
            return None
    if not retained:
        return value.tensor
    partial = None if value.partial is None else SBP.partial(
        tuple(mapping[i] for i in value.partial.axes), value.partial.reduce_op)
    exclusive = None if value.exclusive is None else SBP.exclusive(
        tuple(mapping[i] for i in value.exclusive.axes), value.exclusive.owner_coordinates)
    try:
        return Dist(value.tensor, tuple(policies),
                    Placement(tuple(placement.hierarchy[i] for i in retained),
                              ''.join(placement.name[i] for i in retained),
                              ''.join(placement.hierarchy_levels[i] for i in retained)),
                    partial=partial, exclusive=exclusive)
    except IRSchemaError:
        return None


def chip_view_error(source: IRType, target: IRType) -> str | None:
    """Prove local-mesh edits preserve chip values or exact partial components."""
    from flagmega.ir.core.model import DistributedType as Dist
    from flagmega.ir.core.model import TensorType
    projected_source, projected_target = chip_data_type(source), chip_data_type(target)
    if projected_source is None or projected_target is None:
        return 'Chip view requires resolved block partial/exclusive ownership and expressible chip coordinates.'
    if projected_source == projected_target:
        return None
    if (
        (isinstance(projected_source, Dist) and isinstance(projected_target, Dist))
        and (is_component_shard_subview(projected_source, projected_target))
    ):
        return None
    if (isinstance(projected_source, TensorType) and isinstance(projected_target, Dist)) and (
        projected_source == projected_target.tensor
        and projected_target.partial is None
        and (projected_target.exclusive is None)
    ):
        return None
    return 'Chip view would change or widen device ownership, numerical type, or coordinate layout.'


@lru_cache(maxsize=4096)
def is_component_shard_subview(source: DistributedType, target: DistributedType) -> bool:
    """Containment inside the same value/reduction component, without publishing it.

    Partial ownership is independent of coordinate geometry. Compare geometry
    only after proving the exact component owner and reduction policy agree;
    the original IR and physical backing keep that policy throughout.
    """
    from flagmega.ir.types.sharding.distributed_legality import is_local_shard_subview

    if source.partial != target.partial or source.exclusive != target.exclusive:
        return False
    if source.partial is None:
        return is_local_shard_subview(source, target)
    return is_local_shard_subview(replace(source, partial=None), replace(target, partial=None))


@lru_cache(maxsize=4096)
def chip_shared_backing_type(value: DistributedType, placement: Placement) -> DistributedType | None:
    """Re-express one complete chip component under a new local execution mesh.

    A compact array of CTA components cannot use this representation. Its
    physical layout needs a producer/consumer materialization plan instead.
    Actual shared-memory scope and pointer lifetime are proved by bufferization.
    """
    from flagmega.ir.types.distributed_type import SBP, SBPSplit, SplitStage
    from flagmega.ir.types.sharding.distributed_local_layout import block_owner_count, local_shape

    if block_owner_count(value) != 1:
        return None
    from flagmega.ir.core.model import DistributedType as Dist
    from flagmega.ir.core.model import TensorType
    projected = chip_data_type(value)
    retained = tuple(i for i, level in enumerate(placement.hierarchy_levels) if level != 'b')
    if isinstance(projected, TensorType):
        if retained:
            return None
        return Dist(projected, (SBP.broadcast(),) * projected.rank, placement)
    if not isinstance(projected, Dist):
        return None
    target_chip = Placement(tuple(placement.hierarchy[i] for i in retained),
                            ''.join(placement.name[i] for i in retained),
                            ''.join(placement.hierarchy_levels[i] for i in retained))
    if projected.placement != target_chip:
        return None
    mapping = dict(enumerate(retained))
    policies = tuple(SBP.split(*(SplitStage(tuple(mapping[i] for i in stage.hierarchy_axes), stage.distribution)
                                for stage in policy.stages)) if isinstance(policy, SBPSplit) else policy
                     for policy in projected.axis_policies)
    partial = None if projected.partial is None else SBP.partial(
        tuple(mapping[i] for i in projected.partial.axes), projected.partial.reduce_op)
    exclusive = None if projected.exclusive is None else SBP.exclusive(
        tuple(mapping[i] for i in projected.exclusive.axes), projected.exclusive.owner_coordinates)
    backing = Dist(projected.tensor, policies, placement, partial, exclusive)
    return backing if local_shape(backing) == local_shape(value) else None


def _chip_projected_split(
    policy: SBPSplit,
    placement: Placement,
    block_axes: set[int],
) -> SBP | None:
    """Drop block axes from a split, widening granularity by their extents.

    A chip's region is the union of its blocks' shards, which is contiguous
    only when the block axes are minor to every retained axis.  Split axes are
    ordered major to minor across and within stages, so the retained axes must
    form a prefix of that order; otherwise the projection is inexpressible.
    """

    from flagmega.ir.types.distributed_type import ContiguousSplit, SplitStage

    ordered = tuple(axis for stage in policy.stages for axis in stage.hierarchy_axes)
    minor_blocks = 0
    for axis in reversed(ordered):
        if axis not in block_axes:
            break
        minor_blocks += 1
    kept_count = len(ordered) - minor_blocks
    if any(axis in block_axes for axis in ordered[:kept_count]):
        return None
    stages = []
    remaining = kept_count
    for stage in policy.stages:
        kept = stage.hierarchy_axes[:max(remaining, 0)]
        remaining -= len(stage.hierarchy_axes)
        if not kept:
            break
        distribution = stage.distribution
        # Only axes dropped from within this stage widen its shard.  A stage
        # dropped whole is already described by its parent stage's shard.
        dropped = prod(
            placement.hierarchy[axis]
            for axis in stage.hierarchy_axes[len(kept):]
        )
        if dropped != 1:
            if not isinstance(distribution, ContiguousSplit):
                # A block-cyclic shard interleaves with its siblings, so the
                # union over the dropped owners is not one contiguous shard.
                return None
            if distribution.granularity is not None:
                distribution = ContiguousSplit(distribution.granularity * dropped)
        stages.append(SplitStage(kept, distribution))
    return SBP.split(*stages) if stages else SBP.broadcast()


def _is_contiguous_split_refinement(
    source: SBPSplit,
    target: SBPSplit,
    placement: Placement,
) -> bool:
    """Prove common parent/child contiguous shards without symbolic algebra."""

    from flagmega.ir.types.distributed_type import ContiguousSplit

    if (
        len(target.stages) > len(source.stages)
        and target.stages[:len(source.stages)] == source.stages
    ):
        return all(
            isinstance(stage.distribution, ContiguousSplit)
            for stage in target.stages[len(source.stages):]
        )
    if len(source.stages) != 1 or len(target.stages) != 1:
        return False
    source_stage = source.stages[0]
    target_stage = target.stages[0]
    if not (
        isinstance(source_stage.distribution, ContiguousSplit)
        and isinstance(target_stage.distribution, ContiguousSplit)
    ):
        return False
    source_axes = source_stage.hierarchy_axes
    target_axes = target_stage.hierarchy_axes
    if (
        len(target_axes) <= len(source_axes)
        or target_axes[:len(source_axes)] != source_axes
    ):
        return False
    source_granularity = source_stage.distribution.granularity
    target_granularity = target_stage.distribution.granularity
    if source_granularity is None or target_granularity is None:
        return False
    refinement_factor = prod(
        placement.hierarchy[axis]
        for axis in target_axes[len(source_axes):]
    )
    return source_granularity == target_granularity * refinement_factor
