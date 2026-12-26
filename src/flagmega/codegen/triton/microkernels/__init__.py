# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral semantic-TIR to target-microkernel selection."""

from .attention.attention_primitives import AttentionPrimitiveMicroKernelProvider
from .attention.qkv_rope_with_cache import QKVRoPEWithCacheMicroKernelProvider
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
    registry.add(QKVRoPEWithCacheMicroKernelProvider())
    return registry


__all__ = [
    "AttentionPrimitiveMicroKernelProvider",
    "QKVRoPEWithCacheMicroKernelProvider",
    "TIRMicroKernelContext",
    "TIRMicroKernelProposal",
    "TIRMicroKernelProvider",
    "TIRMicroKernelProviderRegistry",
    "TritonMicroKernelSelectionPolicy",
    "default_triton_microkernel_registry",
]
