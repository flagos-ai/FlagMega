# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Local shard."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.types.dim_expr import Dimension, dim
from flagmega.ir.types.distributed_type import (
    BlockCyclicSplit,
    ContiguousSplit,
    SBPBroadCast,
    SBPSplit,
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


@dataclass(frozen=True)
class ContiguousShardRegion:
    """One rectangular region of the logical tensor."""

    offset: tuple[Dimension, ...]
    shape: tuple[Dimension, ...]


def uniform_contiguous_owner_regions(value_type):
    """Return exact integer origin coefficients for fixed uniform shards.

    Each row expresses the global origin as a linear combination of mesh
    coordinates, followed by its owner-independent active extent. A ragged or
    non-contiguous stage returns None and retains the general symbolic proof.
    """

    hierarchy = value_type.placement.hierarchy
    rows = []
    for extent, policy in zip(value_type.tensor.shape, value_type.axis_policies, strict=True):
        if not extent.is_fixed:
            if isinstance(policy, SBPBroadCast):
                rows.append(((0,) * len(hierarchy), extent))
                continue
            return None
        active = extent.fixed_value
        if active == 0:
            return None
        coefficients = [0] * len(hierarchy)
        if isinstance(policy, SBPSplit):
            for stage in policy.stages:
                shards = _stage_shard_count(stage, hierarchy)
                distribution = stage.distribution
                if isinstance(distribution, ContiguousSplit):
                    granularity = distribution.granularity
                    if granularity is None:
                        if active % shards:
                            return None
                        capacity = active // shards
                    elif granularity.is_fixed:
                        capacity = granularity.fixed_value
                        if active < shards * capacity:
                            return None
                    else:
                        return None
                elif isinstance(distribution, BlockCyclicSplit):
                    capacity = distribution.block_size
                    if active != shards * capacity:
                        return None
                else:
                    return None
                stride = capacity
                for axis in reversed(stage.hierarchy_axes):
                    coefficients[axis] += stride
                    stride *= hierarchy[axis]
                active = capacity
        elif not isinstance(policy, SBPBroadCast):
            return None
        rows.append((tuple(coefficients), active))
    return tuple(rows)


def single_stage_owner_origins(value_type):
    """Exact linear origins without requiring uniform active tail extents."""

    hierarchy = value_type.placement.hierarchy
    rows = []
    for extent, policy in zip(value_type.tensor.shape, value_type.axis_policies, strict=True):
        coefficients = [0] * len(hierarchy)
        if isinstance(policy, SBPSplit):
            if len(policy.stages) != 1:
                return None
            stage = policy.stages[0]
            capacity = _local_capacity(extent, _stage_shard_count(stage, hierarchy), stage)
            if not capacity.is_fixed:
                return None
            stride = capacity.fixed_value
            if isinstance(stage.distribution, BlockCyclicSplit):
                if stride > stage.distribution.block_size:
                    return None
                stride = stage.distribution.block_size
            for axis in reversed(stage.hierarchy_axes):
                coefficients[axis] = stride
                stride *= hierarchy[axis]
        elif not isinstance(policy, SBPBroadCast):
            return None
        rows.append(tuple(coefficients))
    return tuple(rows)


@dataclass(frozen=True)
class LocalShardStageDescriptor:
    """One split stage bound to a placement coordinate."""

    stage: SplitStage
    parent_extent: Dimension
    local_capacity: Dimension
    active_extent: Dimension
    linear_shard_index: Dimension
    shard_count: int

    @property
    def is_contiguous(self) -> bool:
        distribution = self.stage.distribution
        if isinstance(distribution, ContiguousSplit):
            return True
        if isinstance(distribution, BlockCyclicSplit):
            maximum = self.local_capacity.maximum
            return maximum is not None and maximum <= distribution.block_size
        return False  # pragma: no cover - SplitDistribution is closed today.

    def map_local_to_parent(self, local_coordinate: int | str | Dimension) -> Dimension:
        """Map one dense local coordinate into this stage's parent domain."""

        coordinate = dim(local_coordinate)
        distribution = self.stage.distribution
        if isinstance(distribution, ContiguousSplit):
            return (
                self.linear_shard_index * self.local_capacity + coordinate
            ).simplify()
        if isinstance(distribution, BlockCyclicSplit):
            block = distribution.block_size
            return (
                (coordinate // block) * (self.shard_count * block)
                + self.linear_shard_index * block
                + coordinate % block
            ).simplify()
        raise IRSchemaError(  # pragma: no cover - SplitDistribution is closed today.
            f"Unsupported split distribution {type(distribution).__name__}."
        )


@dataclass(frozen=True)
class LocalShardAxisDescriptor:
    """Local capacity, active extent, and mapping for one tensor axis."""

    global_extent: Dimension
    local_capacity: Dimension
    active_extent: Dimension
    stages: tuple[LocalShardStageDescriptor, ...]

    @property
    def is_contiguous(self) -> bool:
        return all(stage.is_contiguous for stage in self.stages)

    @property
    def affine_stride(self) -> int | None:
        """Prove a constant global step throughout the active local domain.

        Compose the same staged map as ``map_local_to_global``. A cyclic
        stage is affine when its input step spans whole blocks, or when the
        complete input interval stays in one block. No sampling of endpoints
        is used: crossing a block boundary with an unaligned step is rejected.
        Empty and singleton domains admit any positive step.
        """

        count = self.active_extent.maximum
        origin, stride = dim(0), 1
        for stage in reversed(self.stages):
            distribution = stage.stage.distribution
            if isinstance(distribution, ContiguousSplit):
                origin = stage.map_local_to_parent(origin)
            elif isinstance(distribution, BlockCyclicSplit):
                block = distribution.block_size
                if stride % block == 0:
                    next_stride = stride * stage.shard_count
                elif (count is not None and origin.is_fixed
                      and origin.fixed_value // block
                      == (origin.fixed_value + max(count - 1, 0) * stride) // block):
                    next_stride = stride
                else:
                    return None
                origin = stage.map_local_to_parent(origin)
                stride = next_stride
            else:  # pragma: no cover - closed SplitDistribution union.
                return None
        return stride

    def map_local_to_global(self, local_coordinate: int | str | Dimension) -> Dimension:
        coordinate = dim(local_coordinate)
        for stage in reversed(self.stages):
            coordinate = stage.map_local_to_parent(coordinate)
        return coordinate.simplify()

    @property
    def local_slice(self) -> slice | None:
        """Express the active local domain as one strided global ``slice``.

        An affine axis selects ``origin + stride * i`` for every active ``i``,
        which is exactly a ``slice``.  Materializers use this to take a view
        instead of gathering a per-element index list, so a whole-axis
        identity selection costs nothing.  ``None`` means the axis genuinely
        needs an index list, or its extent/origin is not statically known.
        """

        stride = self.affine_stride
        if stride is None or stride <= 0:
            return None
        extent = self.active_extent
        origin = self.map_local_to_global(0)
        if not extent.is_fixed or not origin.is_fixed:
            return None
        count = extent.fixed_value
        start = origin.fixed_value
        if count == 0:
            return slice(0, 0, 1)
        return slice(start, start + stride * (count - 1) + 1, stride)


@dataclass(frozen=True)
class LocalShardDescriptor:
    """Canonical dense local domain for one placement owner."""

    distributed_type: DistributedType
    coordinates: tuple[Dimension, ...]
    axes: tuple[LocalShardAxisDescriptor, ...]

    @property
    def local_capacity_shape(self) -> tuple[Dimension, ...]:
        return tuple(axis.local_capacity for axis in self.axes)

    @property
    def active_shape(self) -> tuple[Dimension, ...]:
        return tuple(axis.active_extent for axis in self.axes)

    @property
    def is_contiguous(self) -> bool:
        return all(axis.is_contiguous for axis in self.axes)

    @property
    def contiguous_region(self) -> ContiguousShardRegion | None:
        if not self.is_contiguous:
            return None
        return ContiguousShardRegion(
            tuple(axis.map_local_to_global(0) for axis in self.axes),
            self.active_shape,
        )

    @property
    def partial_axes(self) -> tuple[int, ...]:
        partial = self.distributed_type.partial
        return () if partial is None else tuple(partial.axes)

    @property
    def partial_group_coordinates(self) -> tuple[tuple[int, ...], ...] | None:
        """Fixed-coordinate collective group for a statically bound owner.

        Coordinates outside the partial axes remain fixed, so a Sum partial on
        mesh axis 0 of an 8x16 mesh forms 16 independent groups of eight; it is
        never accidentally reduced across all 128 owners.
        """

        partial_axes = self.partial_axes
        if not partial_axes:
            return ()
        fixed_coordinates: list[int] = []
        for coordinate in self.coordinates:
            if not coordinate.is_fixed:
                return None
            fixed_coordinates.append(coordinate.fixed_value)
        ranges = tuple(
            range(extent) if axis in partial_axes else (fixed_coordinates[axis],)
            for axis, extent in enumerate(
                self.distributed_type.placement.hierarchy
            )
        )
        return tuple(product(*ranges))


@lru_cache(maxsize=16384)
def _local_shard_descriptor_cached(
    distributed_type: DistributedType,
    coordinates: tuple[Dimension, ...],
) -> LocalShardDescriptor:
    return _local_shard_descriptor(distributed_type, coordinates)


def local_shard_descriptor(
    distributed_type: DistributedType,
    coordinates: Sequence[int | str | Dimension],
) -> LocalShardDescriptor:
    """Bind staged SBP splits to one owner coordinate.

    The descriptor is a pure function of the type and its owner coordinate, and
    callers re-derive the same binding repeatedly: ``is_local_shard_subview``
    builds one fixed symbolic coordinate per placement, so on the 45-layer
    profiled graph 52,500 calls cover 5,082 distinct bindings, a 90.3% repeat
    rate.  Normalize the coordinate here so the cache key is hashable, then
    delegate.
    """

    if not isinstance(distributed_type, DistributedType):
        raise TypeError("local_shard_descriptor requires a DistributedType.")
    return _local_shard_descriptor_cached(
        distributed_type, tuple(dim(value) for value in coordinates)
    )


def _local_shard_descriptor(
    distributed_type: DistributedType,
    coordinates: Sequence[int | str | Dimension],
) -> LocalShardDescriptor:
    """Bind staged SBP splits to one owner coordinate.

    ``local_capacity_shape`` is the uniform allocation shape. ``active_shape``
    is owner-specific and may be smaller at tails.  Mapping is retained as
    staged arithmetic for block-cyclic layouts instead of being expanded into
    an unmaintainable index list.
    """

    from flagmega.ir.types.sharding.shard_coordinates import (
        _active_extent,
        _linear_stage_coordinate,
    )

    if not isinstance(distributed_type, DistributedType):
        raise TypeError("local_shard_descriptor requires a DistributedType.")
    placement = distributed_type.placement
    bound_coordinates = tuple(dim(value) for value in coordinates)
    if len(bound_coordinates) != placement.rank:
        raise IRSchemaError(
            f"Shard coordinate rank {len(bound_coordinates)} does not match "
            f"placement rank {placement.rank}."
        )
    for axis, (coordinate, extent) in enumerate(
        zip(bound_coordinates, placement.hierarchy, strict=True)
    ):
        if coordinate.is_fixed and not 0 <= coordinate.fixed_value < extent:
            raise IRSchemaError(
                f"Shard coordinate {coordinate.fixed_value} on placement axis "
                f"{axis} is outside [0, {extent})."
            )

    axes: list[LocalShardAxisDescriptor] = []
    used_hierarchy_axes: set[int] = set()
    for global_extent, policy in zip(
        distributed_type.tensor.shape,
        distributed_type.axis_policies, strict=True,
    ):
        if isinstance(policy, SBPBroadCast):
            axes.append(LocalShardAxisDescriptor(
                global_extent, global_extent, global_extent, ()
            ))
            continue
        if not isinstance(policy, SBPSplit):
            # Partial is represented separately on DistributedType in
            # FlagMega, so an axis policy can only be broadcast or split.
            axes.append(LocalShardAxisDescriptor(
                global_extent, global_extent, global_extent, ()
            ))
            continue

        capacity = global_extent
        for stage in policy.stages:
            capacity = _local_capacity(
                capacity,
                _stage_shard_count(stage, placement.hierarchy),
                stage,
            )

        parent_extent = global_extent
        active_extent = global_extent
        stages: list[LocalShardStageDescriptor] = []
        for stage in policy.stages:
            for hierarchy_axis in stage.hierarchy_axes:
                if hierarchy_axis in used_hierarchy_axes:
                    raise IRSchemaError(
                        f"Placement axis {hierarchy_axis} is assigned to more "
                        "than one tensor split policy."
                    )
                used_hierarchy_axes.add(hierarchy_axis)
            shard_count = _stage_shard_count(stage, placement.hierarchy)
            linear_shard_index = _linear_stage_coordinate(
                stage, bound_coordinates, placement.hierarchy
            )
            stage_capacity = _local_capacity(parent_extent, shard_count, stage)
            active_extent = _active_extent(
                parent_extent,
                stage_capacity,
                linear_shard_index,
                shard_count,
                stage,
            )
            stages.append(LocalShardStageDescriptor(
                stage,
                parent_extent,
                stage_capacity,
                active_extent,
                linear_shard_index,
                shard_count,
            ))
            # nncase intentionally feeds the active owner extent into the next
            # stage.  This preserves staged tail semantics.
            parent_extent = active_extent
        axes.append(LocalShardAxisDescriptor(
            global_extent,
            capacity.simplify(),
            active_extent.simplify(),
            tuple(stages),
        ))
    return LocalShardDescriptor(distributed_type, bound_coordinates, tuple(axes))


from flagmega.ir.types.sharding.shard_coordinates import (
    _local_capacity as _local_capacity,
)
from flagmega.ir.types.sharding.shard_coordinates import (
    _stage_shard_count as _stage_shard_count,
)
from flagmega.ir.types.sharding.shard_coordinates import (
    unravel_placement_index as unravel_placement_index,
)

__all__ = [
    "ContiguousShardRegion",
    "LocalShardAxisDescriptor",
    "LocalShardDescriptor",
    "LocalShardStageDescriptor",
    "aggregate_active_elements",
    "chip_active_element_bounds",
    "local_shard_descriptor",
    "max_chip_active_elements",
    "unravel_placement_index",
]
