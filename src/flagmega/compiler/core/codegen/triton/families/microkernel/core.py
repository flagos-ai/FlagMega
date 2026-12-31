# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-neutral registry for selecting implementations of semantic TIR ops."""

from __future__ import annotations

from flagmega.ir.tir.kernels.microkernel_registry import (
    TIRMicroKernelContext,
    TIRMicroKernelProposal,
    TIRMicroKernelProvider,
    TIRMicroKernelProviderRegistry,
)

_REGISTERED_MICROKERNEL_PROVIDERS: list[type[TIRMicroKernelProvider]] = []


def register_triton_microkernel_provider(cls: type[TIRMicroKernelProvider]) -> type[TIRMicroKernelProvider]:
    """Class decorator registering a Triton microkernel provider for auto-discovery."""
    if cls not in _REGISTERED_MICROKERNEL_PROVIDERS:
        _REGISTERED_MICROKERNEL_PROVIDERS.append(cls)
    return cls


def registered_triton_microkernel_providers() -> tuple[type[TIRMicroKernelProvider], ...]:
    """Return microkernel provider classes registered via ``@register_triton_microkernel_provider``."""
    return tuple(_REGISTERED_MICROKERNEL_PROVIDERS)


__all__ = [
    "TIRMicroKernelContext",
    "TIRMicroKernelProposal",
    "TIRMicroKernelProvider",
    "TIRMicroKernelProviderRegistry",
    "register_triton_microkernel_provider",
    "registered_triton_microkernel_providers",
]
