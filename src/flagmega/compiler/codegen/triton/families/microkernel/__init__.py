# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral semantic-TIR to target-microkernel selection."""

from flagmega.compiler.codegen.triton.families.attention import AttentionPrimitiveMicroKernelProvider

from .core import (
    TIRMicroKernelContext,
    TIRMicroKernelProposal,
    TIRMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
)
from .selection import TritonMicroKernelSelectionPolicy


def default_triton_microkernel_registry() -> TIRMicroKernelProviderRegistry:
    registry = TIRMicroKernelProviderRegistry()
    registry.add(AttentionPrimitiveMicroKernelProvider())
    return registry


__all__ = [
    'AttentionPrimitiveMicroKernelProvider',
    'TIRMicroKernelContext',
    'TIRMicroKernelProposal',
    'TIRMicroKernelProvider',
    'TIRMicroKernelProviderRegistry',
    'TritonMicroKernelSelectionPolicy',
    'default_triton_microkernel_registry',
]
