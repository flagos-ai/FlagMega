# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate bufferization options and default memory spaces."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from flagmega.errors import IRVerificationError
from flagmega.ir.bufferization import (
    AllocationPolicy,
    AllocationStrategy,
    MemoryAllocationScope,
    MemorySharingScope,
    MemorySpace,
)
from flagmega.ir.schemas.pinned_readonly import PinnedReadonlyPlan as PinnedReadonlyPlan


@dataclass(frozen=True)
class BufferizationOptions:
    memory_spaces: tuple[MemorySpace, ...]
    workspace: str = "workspace"
    readonly_data: str = "rdata"
    solver_time_seconds: float = 30.0
    block_local: str | None = None
    optimization_level: str = "optimized"
    barrier_bytes_budget: int = 0
    barrier_fixpoint_rounds: int = 1
    # Target launch meshes with c/d axes load module readonly data by chip.
    # This is supplied before bufferization, when launch_contract metadata has
    # not yet been finalized.
    rdata_chip_sharding: bool = False
    pinned_readonly_plan: PinnedReadonlyPlan | None = None
    # Constants of at least this many bytes lead the readonly pool, largest first.
    rdata_leading_bytes: int = 0

    def __post_init__(self):
        if (isinstance(self.rdata_leading_bytes, bool)
                or not isinstance(self.rdata_leading_bytes, int)
                or self.rdata_leading_bytes < 0):
            raise ValueError("Bufferization rdata_leading_bytes must be a non-negative integer.")
        if self.optimization_level not in {"fast", "optimized"}:
            raise ValueError("Bufferization optimization_level must be 'fast' or 'optimized'.")
        if not isfinite(self.solver_time_seconds) or self.solver_time_seconds <= 0:
            raise ValueError("Bufferization solver_time_seconds must be finite and positive.")
        if (
            isinstance(self.barrier_bytes_budget, bool)
            or not isinstance(self.barrier_bytes_budget, int)
            or self.barrier_bytes_budget < 0
        ):
            raise ValueError("Bufferization barrier_bytes_budget must be a non-negative integer.")
        if (
            isinstance(self.barrier_fixpoint_rounds, bool)
            or not isinstance(self.barrier_fixpoint_rounds, int)
            or self.barrier_fixpoint_rounds < 1
        ):
            raise ValueError("Bufferization barrier_fixpoint_rounds must be a positive integer.")

    @classmethod
    def generic(cls, *, alignment: int = 256, rdata_alignment: int | None = None) -> BufferizationOptions:
        if alignment <= 0 or alignment & (alignment - 1):
            raise IRVerificationError(f"Buffer alignment must be a positive power of two, got {alignment}.")
        ro_alignment = alignment if rdata_alignment is None else rdata_alignment
        if ro_alignment <= 0 or ro_alignment & (ro_alignment - 1):
            raise IRVerificationError(f"Readonly buffer alignment must be a positive power of two, got {ro_alignment}.")
        maximum = (1 << 62) - 1
        return cls(
            (
                MemorySpace(
                    "workspace",
                    "device",
                    alignment,
                    maximum,
                    AllocationStrategy.REUSE,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.FUNCTION,
                    MemorySharingScope.BLOCK,
                ),
                MemorySpace(
                    "rdata",
                    "readonly_device",
                    ro_alignment,
                    maximum,
                    AllocationStrategy.LINEAR,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.MODULE,
                    MemorySharingScope.CHIP,
                ),
                MemorySpace(
                    "external",
                    "external",
                    1,
                    maximum,
                    AllocationStrategy.EXTERNAL,
                    AllocationPolicy.GRANULARITY_ALIGNED,
                    MemoryAllocationScope.EXTERNAL,
                    MemorySharingScope.CHIP,
                ),
            ),
            block_local="workspace",
        )

    @property
    def memory_space_map(self) -> Mapping[str, MemorySpace]:
        return {value.name: value for value in self.memory_spaces}
