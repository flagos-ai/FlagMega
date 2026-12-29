# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral semantic-TIR to target-microkernel selection with auto-discovery."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.selection import (
    ensure_triton_candidate_providers_loaded,
)

from .core import (
    TIRMicroKernelContext,
    TIRMicroKernelProposal,
    TIRMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
    registered_triton_microkernel_providers,
)
from .core import (
    register_triton_microkernel_provider as register_triton_microkernel_provider,
)
from .selection import TritonMicroKernelSelectionPolicy


def default_triton_microkernel_registry() -> TIRMicroKernelProviderRegistry:
    ensure_triton_candidate_providers_loaded()
    registry = TIRMicroKernelProviderRegistry()
    for provider_cls in registered_triton_microkernel_providers():
        registry.add(provider_cls())
    return registry


__all__ = [
    "TIRMicroKernelContext",
    "TIRMicroKernelProposal",
    "TIRMicroKernelProvider",
    "TIRMicroKernelProviderRegistry",
    "TritonMicroKernelSelectionPolicy",
    "default_triton_microkernel_registry",
    "register_triton_microkernel_provider",
]
