# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Physical bufferization analyses and transformations."""

from flagmega.compiler.core.passes.tir.bufferize.allocation import AllocationResult, BufferAllocator, BufferLifetime
from flagmega.compiler.core.passes.tir.bufferize.allocators.first_fit import FirstFitBufferAllocator
from flagmega.compiler.core.passes.tir.bufferize.allocators.sat import SATAllocationResult, SATBufferAllocator
from flagmega.compiler.core.passes.tir.bufferize.analysis.alias_analysis import AliasAnalysis, AliasKind, PhysicalView
from flagmega.compiler.core.passes.tir.bufferize.planner import (
    BufferizationOptions,
    BufferPlanner,
    plan_buffers,
)
from flagmega.compiler.core.passes.tir.bufferize.policy import FttBufferizationPolicy
from flagmega.compiler.core.passes.tir.bufferize.synchronization import plan_memory_synchronization
from flagmega.ir.tir import register_buffer_planner

make_buffer_plan = plan_buffers
register_buffer_planner(plan_buffers)

__all__ = [
    "BufferLifetime",
    "BufferAllocator",
    "AllocationResult",
    "FirstFitBufferAllocator",
    "BufferPlanner",
    "BufferizationOptions",
    "AliasAnalysis",
    "AliasKind",
    "PhysicalView",
    "FttBufferizationPolicy",
    "SATAllocationResult",
    "SATBufferAllocator",
    "plan_buffers",
    "make_buffer_plan",
    "plan_memory_synchronization",
]
