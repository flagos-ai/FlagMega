# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed Triton candidate-family providers with automatic family discovery."""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

from .core import (
    TritonCandidateContext as TritonCandidateContext,
)
from .core import (
    TritonCandidateProposal as TritonCandidateProposal,
)
from .core import (
    TritonCandidateProvider as TritonCandidateProvider,
)
from .core import (
    TritonCandidateProviderRegistry,
    registered_triton_candidate_providers,
)
from .core import (
    register_triton_candidate_provider as register_triton_candidate_provider,
)

_FAMILIES_ROOT = Path(__file__).resolve().parent.parent
_FAMILIES_PACKAGE = "flagmega.compiler.core.codegen.triton.families"
_SKIP_FAMILY_DIRS = frozenset({"bindings", "microkernel", "platforms", "selection", "templates"})
_LOADED = False


def ensure_triton_candidate_providers_loaded() -> None:
    """Import every family module so ``@register_triton_candidate_provider`` decorators execute."""
    global _LOADED
    if _LOADED:
        return
    from flagmega.compiler.ops import ensure_triton_op_codegen_loaded

    ensure_triton_op_codegen_loaded()
    for entry in sorted(_FAMILIES_ROOT.iterdir(), key=lambda p: p.name):
        if entry.name.startswith((".", "_")):
            continue
        if entry.is_file() and entry.suffix == ".py":
            import_module(f"{_FAMILIES_PACKAGE}.{entry.stem}")
        elif entry.is_dir() and entry.name not in _SKIP_FAMILY_DIRS:
            if (entry / "__init__.py").is_file():
                import_module(f"{_FAMILIES_PACKAGE}.{entry.name}")
            for child in sorted(entry.glob("*.py"), key=lambda p: p.name):
                if not child.name.startswith("_"):
                    import_module(f"{_FAMILIES_PACKAGE}.{entry.name}.{child.stem}")
    _LOADED = True


def default_triton_candidate_registry() -> TritonCandidateProviderRegistry:
    ensure_triton_candidate_providers_loaded()
    registry = TritonCandidateProviderRegistry()
    for provider_cls in registered_triton_candidate_providers():
        registry.add(provider_cls())
    return registry


__all__ = [
    "TritonCandidateContext",
    "TritonCandidateProposal",
    "TritonCandidateProvider",
    "TritonCandidateProviderRegistry",
    "default_triton_candidate_registry",
    "ensure_triton_candidate_providers_loaded",
    "register_triton_candidate_provider",
]
