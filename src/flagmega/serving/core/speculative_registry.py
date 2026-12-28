# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry for pluggable speculative decoding providers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from flagmega.errors import ArtifactError


@dataclass(frozen=True)
class SpeculativeProvider:
    """Declarative contract for a speculative decoding session provider."""

    method: str
    validate_sampling: Callable[[Any], None]
    load_session: Callable[..., Any]


_SPECULATIVE_PROVIDERS: dict[str, SpeculativeProvider] = {}
_BUILTINS_LOADED = False


def register_speculative_provider(provider: SpeculativeProvider) -> None:
    _SPECULATIVE_PROVIDERS[provider.method] = provider


def _ensure_builtin_speculative_providers() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from flagmega.serving.speculative.dflash2_speculative import register_dflash2_speculative_provider

    register_dflash2_speculative_provider()


def resolve_speculative_provider(method: str) -> SpeculativeProvider | None:
    _ensure_builtin_speculative_providers()
    return _SPECULATIVE_PROVIDERS.get(method)


def validate_speculative_sampling(manifest: Mapping[str, Any], sampling: Any) -> None:
    descriptor = manifest.get("speculative_decoding")
    if not isinstance(descriptor, Mapping):
        return
    method = descriptor.get("method")
    if not isinstance(method, str):
        return
    provider = resolve_speculative_provider(method)
    if provider is not None:
        provider.validate_sampling(sampling)


def load_registered_speculative_session(
    backend: Any,
    descriptor: Mapping[str, Any],
    *,
    warmup: bool = True,
) -> Any:
    method = descriptor.get("method")
    provider = resolve_speculative_provider(method) if isinstance(method, str) else None
    if provider is None:
        raise ArtifactError("Unsupported speculative decoding provider for this serving backend.")
    return provider.load_session(backend, descriptor, warmup=warmup)


__all__ = [
    "SpeculativeProvider",
    "load_registered_speculative_session",
    "register_speculative_provider",
    "resolve_speculative_provider",
    "validate_speculative_sampling",
]
