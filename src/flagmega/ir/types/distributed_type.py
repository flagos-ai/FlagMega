# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distributed type."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

from flagmega.errors import IRSchemaError
from flagmega.ir.types.dim_expr import Dimension, dim


class ReduceOp(str, Enum):
    SUM = "sum"
    MIN = "min"
    MAX = "max"
    PROD = "prod"


class SplitDistribution:
    """How owners of a placement axis receive a tensor-axis partition."""

    def to_data(self) -> dict[str, object]:
        raise NotImplementedError


@dataclass(frozen=True)
class ContiguousSplit(SplitDistribution):
    granularity: Dimension | None = None

    def __post_init__(self) -> None:
        if self.granularity is not None:
            value = dim(self.granularity)
            if value.is_fixed and value.fixed_value <= 0:
                raise IRSchemaError("Contiguous split granularity must be positive.")
            object.__setattr__(self, "granularity", value)

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "contiguous",
            "granularity": None if self.granularity is None else self.granularity.to_data(),
        }

    def __str__(self) -> str:
        return "C" if self.granularity is None else f"C({self.granularity})"


@dataclass(frozen=True)
class BlockCyclicSplit(SplitDistribution):
    block_size: int

    def __post_init__(self) -> None:
        if isinstance(self.block_size, bool) or self.block_size <= 0:
            raise IRSchemaError("Block-cyclic split block_size must be positive.")

    def to_data(self) -> dict[str, object]:
        return {"kind": "block_cyclic", "block_size": self.block_size}

    def __str__(self) -> str:
        return f"BC({self.block_size})"


@dataclass(frozen=True)
class SplitStage:
    hierarchy_axes: tuple[int, ...]
    distribution: SplitDistribution

    def __post_init__(self) -> None:
        axes = tuple(int(value) for value in self.hierarchy_axes)
        if not axes or any(value < 0 for value in axes) or len(set(axes)) != len(axes):
            raise IRSchemaError("SplitStage axes must be a non-empty unique set of non-negative axes.")
        if not isinstance(self.distribution, SplitDistribution):
            raise IRSchemaError("SplitStage requires a SplitDistribution.")
        object.__setattr__(self, "hierarchy_axes", axes)

    @classmethod
    def contiguous(
        cls,
        hierarchy_axes: Sequence[int],
        granularity: int | str | Dimension | None = None,
    ) -> SplitStage:
        return cls(tuple(hierarchy_axes), ContiguousSplit(None if granularity is None else dim(granularity)))

    @classmethod
    def block_cyclic(cls, hierarchy_axes: Sequence[int], block_size: int) -> SplitStage:
        return cls(tuple(hierarchy_axes), BlockCyclicSplit(block_size))

    def to_data(self) -> dict[str, object]:
        return {
            "hierarchy_axes": list(self.hierarchy_axes),
            "distribution": self.distribution.to_data(),
        }

    def __str__(self) -> str:
        axes = ",".join(str(value) for value in self.hierarchy_axes)
        return f"{self.distribution}@[{axes}]"


class SBP:
    """Split/Broadcast/Exclusive/Partial distribution policies."""

    @staticmethod
    def broadcast() -> SBPBroadCast:
        return SBPBroadCast()

    @staticmethod
    def partial(axes: Sequence[int], reduce_op: ReduceOp | str = ReduceOp.SUM) -> SBPPartial:
        return SBPPartial(tuple(axes), ReduceOp(reduce_op))

    @staticmethod
    def exclusive(
        axes: Sequence[int], owner_coordinates: Sequence[int] | None = None,
    ) -> SBPExclusive:
        return SBPExclusive(tuple(axes), None if owner_coordinates is None else tuple(owner_coordinates))

    @staticmethod
    def split(*stages: SplitStage) -> SBPSplit:
        return SBPSplit(tuple(stages))

    @staticmethod
    def split_contiguous(
        hierarchy_axes: Sequence[int],
        granularity: int | str | Dimension | None = None,
    ) -> SBPSplit:
        return SBP.split(SplitStage.contiguous(hierarchy_axes, granularity))

    @staticmethod
    def split_block_cyclic(hierarchy_axes: Sequence[int], block_size: int) -> SBPSplit:
        return SBP.split(SplitStage.block_cyclic(hierarchy_axes, block_size))

    def to_data(self) -> dict[str, object]:
        raise NotImplementedError


@dataclass(frozen=True)
class SBPBroadCast(SBP):
    def to_data(self) -> dict[str, object]:
        return {"kind": "broadcast"}

    def __str__(self) -> str:
        return "B"


@dataclass(frozen=True)
class SBPExclusive(SBP):
    """One owner per selected mesh-axis group, with all other axes broadcast.

    ``owner_coordinates`` is optional and defaults to zero on the selected
    axes.  E is a value-ownership policy, not a tensor-dimension split, so it
    is carried by ``DistributedType.exclusive`` rather than ``axis_policies``.
    """

    axes: tuple[int, ...]
    owner_coordinates: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        axes = tuple(int(value) for value in self.axes)
        if not axes or any(value < 0 for value in axes) or len(set(axes)) != len(axes):
            raise IRSchemaError("Exclusive axes must be a non-empty unique set of non-negative axes.")
        coordinates = self.owner_coordinates
        if coordinates is not None:
            coordinates = tuple(int(value) for value in coordinates)
            if len(coordinates) != len(axes) or any(value < 0 for value in coordinates):
                raise IRSchemaError("Exclusive owner coordinates must match axes and be non-negative.")
        object.__setattr__(self, "axes", axes)
        object.__setattr__(self, "owner_coordinates", coordinates)

    def to_data(self) -> dict[str, object]:
        return {
            "kind": "exclusive",
            "axes": list(self.axes),
            "owner_coordinates": None if self.owner_coordinates is None else list(self.owner_coordinates),
        }

    def __str__(self) -> str:
        owner = "0" if self.owner_coordinates is None else ",".join(str(value) for value in self.owner_coordinates)
        return f"E([{','.join(str(value) for value in self.axes)}]@[{owner}])"


@dataclass(frozen=True)
class SBPPartial(SBP):
    axes: tuple[int, ...]
    reduce_op: ReduceOp = ReduceOp.SUM

    def __post_init__(self) -> None:
        axes = tuple(int(value) for value in self.axes)
        if not axes or any(value < 0 for value in axes) or len(set(axes)) != len(axes):
            raise IRSchemaError("Partial axes must be a non-empty unique set of non-negative axes.")
        # A reduction names an owner set, unlike the ordered SplitStages that
        # map tensor coordinates. Canonicalize it at the type boundary so all
        # collective consumers agree on the same dense owner enumeration.
        object.__setattr__(self, "axes", tuple(sorted(axes)))
        object.__setattr__(self, "reduce_op", ReduceOp(self.reduce_op))

    def to_data(self) -> dict[str, object]:
        return {"kind": "partial", "axes": list(self.axes), "reduce_op": self.reduce_op.value}

    def __str__(self) -> str:
        return f"P([{','.join(str(value) for value in self.axes)}], {self.reduce_op.value})"


@dataclass(frozen=True)
class SBPSplit(SBP):
    stages: tuple[SplitStage, ...]

    def __post_init__(self) -> None:
        stages = tuple(self.stages)
        if not stages:
            raise IRSchemaError("A split policy requires at least one SplitStage.")
        axes = tuple(axis for stage in stages for axis in stage.hierarchy_axes)
        if len(set(axes)) != len(axes):
            raise IRSchemaError("A hierarchy axis can occur in only one SplitStage.")
        object.__setattr__(self, "stages", stages)

    @property
    def hierarchy_axes(self) -> tuple[int, ...]:
        return tuple(axis for stage in self.stages for axis in stage.hierarchy_axes)

    @property
    def is_contiguous(self) -> bool:
        return all(isinstance(stage.distribution, ContiguousSplit) for stage in self.stages)

    def to_data(self) -> dict[str, object]:
        return {"kind": "split", "stages": [stage.to_data() for stage in self.stages]}

    def __str__(self) -> str:
        return "S(" + ", ".join(str(stage) for stage in self.stages) + ")"


@dataclass(frozen=True)
class Placement:
    hierarchy: tuple[int, ...]
    name: str
    hierarchy_levels: str

    def __post_init__(self) -> None:
        hierarchy = tuple(int(value) for value in self.hierarchy)
        if not hierarchy or any(value <= 0 for value in hierarchy):
            raise IRSchemaError("Placement hierarchy must contain positive dimensions.")
        names = self.normalize_axis_string(self.name)
        if len(names) != len(hierarchy):
            raise IRSchemaError(f"Placement name {self.name!r} must contain {len(hierarchy)} axes.")
        levels = self.normalize_hierarchy_levels(self.hierarchy_levels, len(hierarchy))
        object.__setattr__(self, "hierarchy", hierarchy)
        object.__setattr__(self, "name", names)
        object.__setattr__(self, "hierarchy_levels", levels)

    @property
    def rank(self) -> int:
        return len(self.hierarchy)

    @property
    def size(self) -> int:
        result = 1
        for value in self.hierarchy:
            result *= value
        return result

    @property
    def normalized_hierarchy_names(self) -> str:
        return self.name

    @property
    def normalized_hierarchy_levels(self) -> str:
        return self.hierarchy_levels

    def is_physical_block_axis(self, axis: int) -> bool:
        return self.hierarchy_levels[axis] == "b"

    def physical_level_size(self, level: str) -> int:
        wanted = level.lower()
        result = 1
        for axis, axis_level in enumerate(self.hierarchy_levels):
            if axis_level == wanted:
                result *= self.hierarchy[axis]
        return result

    def to_data(self) -> dict[str, object]:
        return {
            "hierarchy": list(self.hierarchy),
            "name": self.name,
            "hierarchy_levels": self.hierarchy_levels,
        }

    @staticmethod
    def normalize_axis_string(value: str | None) -> str:
        return "".join(character for character in (value or "") if character.isalnum())

    @staticmethod
    def normalize_hierarchy_levels(value: str | None, rank: int) -> str:
        levels = Placement.normalize_axis_string(value).lower()
        if len(levels) != rank or any(level not in {"c", "d", "b"} for level in levels):
            raise IRSchemaError(
                f"Placement hierarchy_levels must have {rank} entries drawn from c/d/b, got {value!r}.")
        return levels

    def __str__(self) -> str:
        return "[" + ",".join(f"{name}:{size}" for name, size in zip(self.name, self.hierarchy, strict=True)) + "]"


def sbp_from_data(data: Mapping[str, object]) -> SBP:
    kind = str(data.get("kind"))
    if kind == "broadcast":
        return SBP.broadcast()
    if kind == "partial":
        return SBP.partial(tuple(int(value) for value in data.get("axes", ())), str(data.get("reduce_op", "sum")))
    if kind == "exclusive":
        raw = data.get("owner_coordinates")
        return SBP.exclusive(
            tuple(int(value) for value in data.get("axes", ())),
            None if raw is None else tuple(int(value) for value in raw),
        )
    if kind == "split":
        return SBP.split(*(split_stage_from_data(value) for value in data.get("stages", ())))  # type: ignore[arg-type]
    raise IRSchemaError(f"Unknown SBP kind {kind!r}.")


def split_stage_from_data(data: Mapping[str, object]) -> SplitStage:
    distribution = data.get("distribution")
    if not isinstance(distribution, Mapping):
        raise IRSchemaError("SplitStage distribution must be an object.")
    kind = str(distribution.get("kind"))
    axes = tuple(int(value) for value in data.get("hierarchy_axes", ()))
    if kind == "contiguous":
        granularity = distribution.get("granularity")
        return SplitStage.contiguous(
            axes,
            None if granularity is None else Dimension.from_data(granularity),  # type: ignore[arg-type]
        )
    if kind == "block_cyclic":
        return SplitStage.block_cyclic(axes, int(distribution["block_size"]))
    raise IRSchemaError(f"Unknown split distribution kind {kind!r}.")


def placement_from_data(data: Mapping[str, object]) -> Placement:
    return Placement(
        tuple(int(value) for value in data.get("hierarchy", ())),
        str(data.get("name", "")),
        str(data.get("hierarchy_levels", "")),
    )


from flagmega.ir.types.sharding.distributed_chip_views import (
    boxing_crossing_chip_axes as boxing_crossing_chip_axes,
)
from flagmega.ir.types.sharding.distributed_chip_views import (
    boxing_reads_peer_chips as boxing_reads_peer_chips,
)
from flagmega.ir.types.sharding.distributed_chip_views import (
    chip_data_type as chip_data_type,
)
from flagmega.ir.types.sharding.distributed_chip_views import (
    chip_shared_backing_type as chip_shared_backing_type,
)
from flagmega.ir.types.sharding.distributed_chip_views import (
    chip_view_error as chip_view_error,
)
from flagmega.ir.types.sharding.distributed_chip_views import (
    is_component_shard_subview as is_component_shard_subview,
)
from flagmega.ir.types.sharding.distributed_legality import (
    is_distributable as is_distributable,
)
from flagmega.ir.types.sharding.distributed_legality import (
    is_local_shard_subview as is_local_shard_subview,
)
from flagmega.ir.types.sharding.distributed_legality import (
    sharded_view_error as sharded_view_error,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    block_owner_axes as block_owner_axes,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    block_owner_count as block_owner_count,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    chip_owner_axes as chip_owner_axes,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    chip_owner_count as chip_owner_count,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    distributed_type_signature as distributed_type_signature,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    exclusive_owner_count as exclusive_owner_count,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    exclusive_transition_axes as exclusive_transition_axes,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    is_exclusive as is_exclusive,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    is_fully_replicated as is_fully_replicated,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    is_fully_sharded_across_placement as is_fully_sharded_across_placement,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    launch_chip_count as launch_chip_count,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    leaf_candidate_policies as leaf_candidate_policies,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    local_shape as local_shape,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    local_tensor_type as local_tensor_type,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    placement_owner_count as placement_owner_count,
)
from flagmega.ir.types.sharding.distributed_local_layout import (
    scale_split_units as scale_split_units,
)

__all__ = [
    "BlockCyclicSplit",
    "ContiguousSplit",
    "Placement",
    "ReduceOp",
    "SBP",
    "SBPBroadCast",
    "SBPExclusive",
    "SBPPartial",
    "SBPSplit",
    "SplitDistribution",
    "SplitStage",
    "distributed_type_signature",
    "is_distributable",
    "is_fully_sharded_across_placement",
    "is_fully_replicated",
    "is_exclusive",
    "exclusive_owner_count",
    "exclusive_transition_axes",
    "is_local_shard_subview",
    "boxing_crossing_chip_axes",
    "boxing_reads_peer_chips",
    "leaf_candidate_policies",
    "local_shape",
    "local_tensor_type",
    "placement_owner_count",
    "scale_split_units",
    "sharded_view_error",
    "placement_from_data",
    "sbp_from_data",
]
