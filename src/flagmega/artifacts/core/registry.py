# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Extension registries decoupling artifact core mechanisms from slice policies."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SectionVerifier = Callable[[Path, Any], None]
ArtifactFormatHandler = Callable[
    [Path, Mapping[str, Any], bool, bool, Mapping[str, object] | None],
    tuple[dict[str, object], Any, Any],
]


class SectionVerifierRegistry:
    """Maps section kind strings to custom integrity verifier callbacks."""

    def __init__(self) -> None:
        self._verifiers: dict[str, SectionVerifier] = {}

    def register(self, kind: str, verifier: SectionVerifier) -> None:
        self._verifiers[kind] = verifier

    def get(self, kind: str) -> SectionVerifier | None:
        return self._verifiers.get(kind)

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(self._verifiers)


class ArtifactFormatRegistry:
    """Maps top-level manifest schema identifiers to alternate artifact loaders."""

    def __init__(self) -> None:
        self._handlers: dict[str, ArtifactFormatHandler] = {}

    def register(self, schema: str, handler: ArtifactFormatHandler) -> None:
        self._handlers[schema] = handler

    def get(self, schema: str) -> ArtifactFormatHandler | None:
        return self._handlers.get(schema)

    @property
    def schemas(self) -> tuple[str, ...]:
        return tuple(self._handlers)


@dataclass(frozen=True)
class ServeBackendPlugin:
    """Backend-specific binary asset staging and verification hooks for serve bundles."""

    backend: str
    copy_binary_assets: Callable[..., dict[str, dict[str, Any]]]
    always_hash_files: Callable[[Mapping[str, Any]], frozenset[str]]
    required_files: Callable[[Mapping[str, Any]], tuple[str, ...]]
    verify_layout: Callable[[Path, Mapping[str, Any], Mapping[str, Any]], tuple[dict[str, Any], Any, Any]]
    finalize_codegen: Callable[[dict[str, Any], Mapping[str, Mapping[str, Any]]], None] | None = None
    write_multi_program_bundle: Callable[..., Any] | None = None


class ServeBackendRegistry:
    """Registry of serve-bundle backend plugins keyed by ``codegen_backend``."""

    def __init__(self) -> None:
        self._plugins: dict[str, ServeBackendPlugin] = {}

    def register(self, plugin: ServeBackendPlugin) -> None:
        self._plugins[plugin.backend] = plugin

    def get(self, backend: str) -> ServeBackendPlugin | None:
        return self._plugins.get(backend)

    @property
    def backends(self) -> tuple[str, ...]:
        return tuple(self._plugins)


@dataclass(frozen=True)
class ServeAssetPlugin:
    """Optional auxiliary-asset plugin for serve bundle packaging and verification."""

    name: str
    required_files: Callable[[Mapping[str, Any]], tuple[str, ...]]
    attach_assets: Callable[..., None] | None = None
    copy_shared_assets: Callable[..., None] | None = None
    prepare_sources: Callable[..., Any] | None = None
    manifest_key: str | None = None


class ServeAssetRegistry:
    """Registry of optional serve-bundle asset plugins."""

    def __init__(self) -> None:
        self._plugins: dict[str, ServeAssetPlugin] = {}

    def register(self, plugin: ServeAssetPlugin) -> None:
        self._plugins[plugin.name] = plugin

    def get(self, name: str) -> ServeAssetPlugin | None:
        return self._plugins.get(name)

    def all_plugins(self) -> tuple[ServeAssetPlugin, ...]:
        return tuple(self._plugins.values())

    def collect_required_files(self, manifest: Mapping[str, Any]) -> tuple[str, ...]:
        required: list[str] = []
        for plugin in self._plugins.values():
            required.extend(plugin.required_files(manifest))
        return tuple(required)


DEFAULT_SECTION_VERIFIERS = SectionVerifierRegistry()
DEFAULT_ARTIFACT_FORMATS = ArtifactFormatRegistry()
DEFAULT_SERVE_BACKENDS = ServeBackendRegistry()
DEFAULT_SERVE_ASSETS = ServeAssetRegistry()

__all__ = [
    "DEFAULT_ARTIFACT_FORMATS",
    "DEFAULT_SECTION_VERIFIERS",
    "DEFAULT_SERVE_ASSETS",
    "DEFAULT_SERVE_BACKENDS",
    "ArtifactFormatHandler",
    "ArtifactFormatRegistry",
    "SectionVerifier",
    "SectionVerifierRegistry",
    "ServeAssetPlugin",
    "ServeAssetRegistry",
    "ServeBackendPlugin",
    "ServeBackendRegistry",
]
