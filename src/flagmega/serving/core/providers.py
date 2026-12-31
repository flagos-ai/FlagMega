# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Registry for pluggable serve-only and multi-part serving providers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ServeProvider:
    """Declarative contract for an external or serve-only serving provider."""

    name: str
    matches_directory: Callable[[Path], bool] | None = None
    matches_manifest: Callable[[Mapping[str, Any]], bool] | None = None
    matches_unpacked: Callable[[Path], bool] | None = None
    matches_record: Callable[[Any], bool] | None = None
    matches_chat_parts: Callable[[Sequence[Path], Any], bool] | None = None
    verify_artifact: Callable[..., Any] | None = None
    verify_cli: Callable[..., dict[str, Any]] | None = None
    register_local_details: Callable[..., tuple[dict[str, Any], str]] | None = None
    export_artifact: Callable[..., Any] | None = None
    publish_result: Callable[..., Any] | None = None
    open_session: Callable[[Any, Any], Any] | None = None
    open_chat_backend: Callable[..., Any] | None = None
    supports_prefill_artifacts: bool = True
    supports_speculative_export: bool = True


_PROVIDERS: dict[str, ServeProvider] = {}
_BUILTINS_LOADED = False


def register_serve_provider(provider: ServeProvider) -> None:
    _PROVIDERS[provider.name] = provider


def _ensure_builtin_providers() -> None:
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    _BUILTINS_LOADED = True
    from flagmega.serving.providers.arm_ggml import register_arm_ggml_provider
    from flagmega.serving.providers.hexagon import register_hexagon_providers

    register_arm_ggml_provider()
    register_hexagon_providers()


def registered_serve_providers() -> tuple[ServeProvider, ...]:
    _ensure_builtin_providers()
    return tuple(_PROVIDERS.values())


def find_provider_for_directory(path: Path) -> ServeProvider | None:
    for provider in registered_serve_providers():
        if provider.matches_directory is not None and provider.matches_directory(path):
            return provider
    return None


def find_provider_for_manifest(manifest: Mapping[str, Any]) -> ServeProvider | None:
    for provider in registered_serve_providers():
        if provider.matches_manifest is not None and provider.matches_manifest(manifest):
            return provider
    return None


def find_provider_for_unpacked(source_dir: Path) -> ServeProvider | None:
    for provider in registered_serve_providers():
        if provider.matches_unpacked is not None and provider.matches_unpacked(source_dir):
            return provider
    return None


def find_provider_for_record(record: Any) -> ServeProvider | None:
    for provider in registered_serve_providers():
        if provider.matches_record is not None and provider.matches_record(record):
            return provider
    return None


def find_provider_for_chat(parts: Sequence[Path], args: Any) -> ServeProvider | None:
    for provider in registered_serve_providers():
        if provider.matches_chat_parts is not None and provider.matches_chat_parts(parts, args):
            return provider
    return None


__all__ = [
    "ServeProvider",
    "find_provider_for_chat",
    "find_provider_for_directory",
    "find_provider_for_manifest",
    "find_provider_for_record",
    "find_provider_for_unpacked",
    "register_serve_provider",
    "registered_serve_providers",
]
