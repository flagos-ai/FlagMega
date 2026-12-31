# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Operator cost records and tensor size utilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import prod

from flagmega.ir.core.model import IRType, TensorType


class CostKind(str, Enum):
    """Confidence/source class for an op-local analytic estimate."""

    EXACT = "exact"
    ANALYTIC = "analytic"
    HEURISTIC = "heuristic"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class OpCost:
    # ``None`` means unknown, never zero.  This matters because agent-driven
    # selection must not receive fabricated free operations when a model is
    # incomplete.
    flops: int | None = None
    bytes_read: int | None = None
    bytes_written: int | None = None
    communication_bytes: int | None = None
    synchronizations: int | None = None
    kind: CostKind = CostKind.UNKNOWN
    model: str = "op-definition/v1"
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        values = (
            self.flops,
            self.bytes_read,
            self.bytes_written,
            self.communication_bytes,
            self.synchronizations,
        )
        if any(value is not None and (isinstance(value, bool) or value < 0) for value in values):
            raise ValueError("OpCost factors must be non-negative integers or None.")
        object.__setattr__(self, "kind", CostKind(self.kind))
        object.__setattr__(self, "notes", tuple(str(value) for value in self.notes))
        if not self.model:
            raise ValueError("OpCost requires a non-empty model identifier.")
        if self.kind is CostKind.UNKNOWN and any(value is not None for value in values):
            object.__setattr__(self, "kind", CostKind.ANALYTIC)

    @property
    def unknown_factors(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, value in (
                ("flops", self.flops),
                ("bytes_read", self.bytes_read),
                ("bytes_written", self.bytes_written),
                ("communication_bytes", self.communication_bytes),
                ("synchronizations", self.synchronizations),
            )
            if value is None
        )

    @property
    def is_complete(self) -> bool:
        return not self.unknown_factors

    @classmethod
    def exact_zero(cls, *, notes: tuple[str, ...] = ()) -> OpCost:
        return cls(0, 0, 0, 0, 0, CostKind.EXACT, "semantic-zero/v1", notes)


@dataclass(frozen=True)
class OpCostFactors:
    """Target-aggregatable execution factors for one candidate call.

    ``OpCost`` remains the architecture-independent metric/coverage record.
    These factors mirror nncase's executable cost-factor vocabulary: an op
    definition computes them from its candidate operand/result types, while a
    target machine decides how bandwidth, latency, parallel blocks and
    synchronization turn them into one search objective.
    """

    host_cycles: int = 0
    # Target-scaled arithmetic is kept separate from already-normalized host
    # cycles.  This lets an op describe useful work without embedding a
    # machine throughput in its definition; the target folds both paths into
    # the same overlapped compute term.
    elementwise_operations: int = 0
    simt_fma_operations: int = 0
    block_local_memory_load_bytes: int = 0
    block_local_memory_store_bytes: int = 0
    chip_global_memory_load_bytes: int = 0
    chip_global_memory_store_bytes: int = 0
    block_synchronizations: int = 0
    grid_synchronizations: int = 0
    communication_cycles: int = 0
    # Already summed across executing blocks on the busiest chip, additive to
    # the per-block traffic above. Each chip has an independent bandwidth
    # budget; masked/ragged accesses use active elements, not padded capacity.
    chip_aggregate_memory_load_bytes: int = 0
    chip_aggregate_memory_store_bytes: int = 0

    tensor_core_mac_operations: int = 0
    dp4a_mac_operations: int = 0
    inter_chip_load_bytes: int = 0
    inter_chip_store_bytes: int = 0
    inter_chip_synchronizations: int = 0

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("OpCostFactors values must be non-negative integers.")


def tensor_elements(value: TensorType) -> int | None:
    dimensions = [dimension.value for dimension in value.shape]
    if any(dimension is None for dimension in dimensions):
        return None
    lanes = getattr(value.dtype, "lane_count", 1)
    return prod(dimensions) * lanes  # type: ignore[arg-type]


def tensor_nbytes(value: TensorType) -> int | None:
    dimensions = [dimension.value for dimension in value.shape]
    if any(dimension is None for dimension in dimensions):
        return None
    # A VectorType is one physical tensor element whose ``itemsize`` already
    # includes every lane.  ``tensor_elements`` instead returns the scalar
    # logical element count, so multiplying the two would count lanes twice.
    return prod(dimensions) * value.dtype.itemsize  # type: ignore[arg-type]


def _local_cost_type(value: IRType) -> IRType:
    from flagmega.ir.core.model import DistributedType, TupleType
    from flagmega.ir.types.distributed_type import local_tensor_type

    if isinstance(value, DistributedType):
        return local_tensor_type(value)
    if isinstance(value, TupleType):
        return TupleType(tuple(_local_cost_type(field) for field in value.fields))
    return value
