# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed local layout."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import combinations, product
from math import prod
from typing import TYPE_CHECKING

from flagmega.errors import IRSchemaError
from flagmega.ir.types.dim_expr import Dimension, ceil_div, try_div_exactly

if TYPE_CHECKING:
    from flagmega.ir.core.model import DistributedType, TensorType

from flagmega.ir.types.distributed_type import SBP, Placement, SBPSplit


def is_fully_replicated(value: DistributedType) -> bool:
    """Return whether every placement owner holds the complete tensor."""

    from flagmega.ir.types.distributed_type import SBPBroadCast

    return value.partial is None and value.exclusive is None and all(
        isinstance(policy, SBPBroadCast) for policy in value.axis_policies
    )


def is_exclusive(value: DistributedType) -> bool:
    return value.exclusive is not None


def exclusive_owner_count(value: DistributedType) -> int:
    if value.exclusive is None:
        return placement_owner_count(value)
    return prod(value.placement.hierarchy[axis] for axis in value.exclusive.axes)


def exclusive_transition_axes(
    source: DistributedType,
    target: DistributedType,
) -> tuple[int, ...] | None:
    """Return the mesh group required for a B/E ownership transition."""

    if (
        source.placement != target.placement
        or source.partial is not None
        or target.partial is not None
        or source.axis_policies != target.axis_policies
        or source.exclusive == target.exclusive
        or (source.exclusive is None and target.exclusive is None)
    ):
        return None
    axes = set(() if source.exclusive is None else source.exclusive.axes)
    axes.update(() if target.exclusive is None else target.exclusive.axes)
    return tuple(sorted(axes))


def _has_partial(value: DistributedType) -> bool:
    from flagmega.ir.types.distributed_type import SBPPartial

    return value.partial is not None or any(
        isinstance(policy, SBPPartial) for policy in value.axis_policies
    )


def _has_only_split_or_broadcast(value: DistributedType) -> bool:
    from flagmega.ir.types.distributed_type import SBPBroadCast, SBPSplit

    return all(
        isinstance(policy, (SBPSplit, SBPBroadCast))
        for policy in value.axis_policies
    )


def scale_split_units(
    split: SBPSplit,
    numerator: int,
    denominator: int,
) -> SBPSplit | None:
    """Scale explicit split units across pack/unpack element boundaries."""

    from flagmega.ir.types.distributed_type import SBP, BlockCyclicSplit, ContiguousSplit, SplitStage

    if numerator <= 0 or denominator <= 0:
        return None
    common = _greatest_common_divisor(numerator, denominator)
    numerator //= common
    denominator //= common
    stages: list[SplitStage] = []
    for stage in split.stages:
        distribution = stage.distribution
        if isinstance(distribution, ContiguousSplit):
            if distribution.granularity is None:
                scaled = distribution
            else:
                granularity = try_div_exactly(
                    distribution.granularity * numerator,
                    denominator,
                )
                if granularity is None:
                    return None
                scaled = ContiguousSplit(granularity)
        elif isinstance(distribution, BlockCyclicSplit):
            block = distribution.block_size * numerator
            if block % denominator:
                return None
            scaled = BlockCyclicSplit(block // denominator)
        else:  # pragma: no cover - sealed by SplitDistribution today.
            return None
        stages.append(SplitStage(stage.hierarchy_axes, scaled))
    return SBP.split(*stages)


def _greatest_common_divisor(lhs: int, rhs: int) -> int:
    while rhs:
        lhs, rhs = rhs, lhs % rhs
    return lhs


def local_shape(distributed_type: DistributedType) -> tuple[Dimension, ...]:
    """Return the maximum dense component shape held by one placement owner.

    Contiguous stages divide the active extent. Block-cyclic stages reserve
    enough whole blocks for the owner with the largest component. Partial and
    broadcast axes do not divide a tensor dimension.
    """

    from flagmega.ir.types.distributed_type import BlockCyclicSplit, ContiguousSplit, SBPSplit

    result: list[Dimension] = []
    for dimension, policy in zip(
        distributed_type.tensor.shape,
        distributed_type.axis_policies, strict=True,
    ):
        extent = dimension
        if isinstance(policy, SBPSplit):
            for stage in policy.stages:
                owners = 1
                for hierarchy_axis in stage.hierarchy_axes:
                    owners *= distributed_type.placement.hierarchy[hierarchy_axis]
                if isinstance(stage.distribution, ContiguousSplit):
                    extent = (
                        stage.distribution.granularity
                        if stage.distribution.granularity is not None
                        else ceil_div(extent, owners)
                    )
                elif isinstance(stage.distribution, BlockCyclicSplit):
                    block = stage.distribution.block_size
                    extent = ceil_div(ceil_div(extent, block), owners) * block
                else:  # pragma: no cover - sealed by SplitDistribution today.
                    raise IRSchemaError(
                        f"Unsupported split distribution {type(stage.distribution).__name__}."
                    )
        result.append(extent.simplify())
    return tuple(result)


def local_tensor_type(distributed_type: DistributedType) -> TensorType:
    """Return the dense per-owner tensor type used for physical sizing."""

    from flagmega.ir.core.model import TensorType

    return TensorType(
        distributed_type.tensor.dtype,
        local_shape(distributed_type),
        distributed_type.tensor.layout,
    )


def placement_owner_count(distributed_type: DistributedType) -> int:
    result = 1
    for extent in distributed_type.placement.hierarchy:
        result *= extent
    return result


def chip_owner_axes(distributed_type: DistributedType) -> tuple[int, ...]:
    """Placement axes represented by one chip-local image segment."""

    return tuple(
        axis
        for axis, level in enumerate(distributed_type.placement.hierarchy_levels)
        if level in {"c", "d"}
    )


def block_owner_axes(distributed_type: DistributedType) -> tuple[int, ...]:
    """Block axes that own distinct components of a chip-local allocation.

    A broadcast tensor does not need one readonly copy per block.  Only block
    axes named by a split, partial, or exclusive SBP policy contribute an
    owner component; this keeps chip-local replicated weights at one component
    while preserving block-local shards for tensors that actually differ per
    block.
    """

    from flagmega.ir.types.distributed_type import SBPExclusive, SBPPartial, SBPSplit

    block_axes = {
        axis
        for axis, level in enumerate(distributed_type.placement.hierarchy_levels)
        if level == "b"
    }
    owners: set[int] = set()
    for policy in distributed_type.axis_policies:
        if isinstance(policy, SBPSplit):
            owners.update(axis for stage in policy.stages for axis in stage.hierarchy_axes)
        elif isinstance(policy, (SBPPartial, SBPExclusive)):
            owners.update(policy.axes)
    return tuple(axis for axis in sorted(block_axes) if axis in owners)


def chip_owner_count(distributed_type: DistributedType) -> int:
    result = 1
    for axis in chip_owner_axes(distributed_type):
        result *= distributed_type.placement.hierarchy[axis]
    return result


def block_owner_count(distributed_type: DistributedType) -> int:
    result = 1
    for axis in block_owner_axes(distributed_type):
        result *= distributed_type.placement.hierarchy[axis]
    return result


def launch_chip_count(module) -> int:
    """Number of chip-local rdata segments in the launch mesh."""

    launch = getattr(module, "metadata", {}).get("launch_contract", {})
    mesh = launch.get("grid_mesh") if isinstance(launch, Mapping) else None
    if not isinstance(mesh, Mapping):
        return 1
    hierarchy = tuple(int(value) for value in mesh.get("hierarchy", ()))
    levels = str(mesh.get("hierarchy_levels", ""))
    if not hierarchy or len(hierarchy) != len(levels):
        return 1
    result = 1
    for extent, level in zip(hierarchy, levels, strict=True):
        if level in {"c", "d"}:
            result *= extent
    return result


def is_fully_sharded_across_placement(distributed_type: DistributedType) -> bool:
    from flagmega.ir.types.distributed_type import SBPSplit

    split_axes = {
        hierarchy_axis
        for policy in distributed_type.axis_policies
        if isinstance(policy, SBPSplit)
        for hierarchy_axis in policy.hierarchy_axes
    }
    return bool(distributed_type.placement.rank) and len(split_axes) == distributed_type.placement.rank


def leaf_candidate_policies(
    tensor: TensorType,
    placement: Placement,
    *,
    split_candidates: Callable[[TensorType, int, tuple[int, ...]], Sequence[SBPSplit]] | None = None,
) -> tuple[tuple[SBP, ...], ...]:
    """Port of nncase ``DistributedUtility.GetLeafCandidatePolicies``.

    Every tensor axis may be broadcast or split by any non-empty combination
    of placement axes when a fixed extent divides exactly.  Cartesian products
    are filtered by the same one-owner-axis-per-tensor-axis invariant.
    A target may supply the split distributions without introducing a compiler
    policy dependency into IR; the default remains portable contiguous SBP.
    """

    from flagmega.ir.types.sharding.distributed_legality import is_distributable

    placement_combinations = tuple(
        axes
        for count in range(1, placement.rank + 1)
        for axes in combinations(range(placement.rank), count)
    )
    by_tensor_axis: list[tuple[SBP, ...]] = []
    for tensor_axis, dimension in enumerate(tensor.shape):
        values: list[SBP] = []
        for axes in placement_combinations:
            divisor = 1
            for axis in axes:
                divisor *= placement.hierarchy[axis]
            if divisor > 1 and (not dimension.is_fixed or dimension.fixed_value % divisor == 0):
                granularity = None if not dimension.is_fixed else dimension.fixed_value // divisor
                candidates = (
                    (SBP.split_contiguous(axes, granularity),)
                    if split_candidates is None
                    else split_candidates(tensor, tensor_axis, axes)
                )
                for candidate in candidates:
                    if candidate not in values:
                        values.append(candidate)
        values.append(SBP.broadcast())
        by_tensor_axis.append(tuple(values))
    return tuple(
        tuple(candidate)
        for candidate in product(*by_tensor_axis)
        if is_distributable(tensor, candidate, placement)
    )


def distributed_type_signature(value: DistributedType) -> str:
    policies = ",".join(str(policy) for policy in value.axis_policies)
    partial = "" if value.partial is None else f";partial={value.partial}"
    return f"{value.placement}:{policies}{partial}"
