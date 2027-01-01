# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit architecture/model-type importer registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Protocol

from flagmega.compiler.core.importer.core.checkpoint import Checkpoint
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.errors import ImporterError
from flagmega.ir import IRModule


class LayerImporter(Protocol):
    def __call__(self, checkpoint: Checkpoint, layer: int, revision: str | None, /, *,
                 batch: RaggedBatch) -> IRModule: ...


class ModelImporter(Protocol):
    def __call__(self, checkpoint: Checkpoint, revision: str | None, /, *,
                 batch: RaggedBatch) -> IRModule: ...


@dataclass(frozen=True)
class ModelImporterSpec:
    name: str
    architectures: frozenset[str]
    model_types: frozenset[str]
    import_layer: LayerImporter
    import_model: ModelImporter | None = None
    numerical_profiles: Mapping[str, Callable[[IRModule], IRModule]] = field(default_factory=dict)
    supports_explicit_context_options: bool = False
    shared_model_types: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        object.__setattr__(self, "architectures", frozenset(str(value) for value in self.architectures))
        object.__setattr__(self, "model_types", frozenset(str(value) for value in self.model_types))
        object.__setattr__(self, "shared_model_types", frozenset(str(value) for value in self.shared_model_types))
        if self.shared_model_types and not self.architectures:
            raise ImporterError("Sharing a model_type requires an explicit importer architecture.")
        if not self.name or not self.architectures and not self.model_types:
            raise ImporterError("Importer spec requires a name and architecture or model_type key.")
        if not callable(self.import_layer) or self.import_model is not None and not callable(self.import_model):
            raise ImporterError(f"Importer spec {self.name!r} callbacks must be callable.")
        profiles = dict(self.numerical_profiles)
        if any(
            not isinstance(name, str) or not name or name in {"default", "nncase"} or not callable(callback)
            for name, callback in profiles.items()
        ):
            raise ImporterError(
                "Numerical profiles require nonempty names and callable import transforms; default and nncase are "
                "reserved."
            )
        object.__setattr__(self, "numerical_profiles", MappingProxyType(profiles))

    def numerical_transform(self, profile: str) -> Callable[[IRModule], IRModule]:
        if profile in {"default", "nncase"}:
            return lambda module: module
        if profile not in self.numerical_profiles:
            raise ImporterError(
                f"Importer {self.name!r} does not support numerical profile {profile!r}; "
                f"available: {('default', 'nncase', *self.numerical_profiles)}.")
        return self.numerical_profiles[profile]

    def matches(self, config: Mapping[str, object]) -> bool:
        return bool(self.architectures & _configured_architectures(config)
                    or str(config.get("model_type", "")) in self.model_types)


def _configured_architectures(config: Mapping[str, object]) -> set[str]:
    architectures = {str(value) for value in config.get("architectures", ())}
    if "_class_name" in config:
        architectures.add(str(config["_class_name"]))
    return architectures


class ModelImporterRegistry:
    def __init__(self, *, loader: Callable[[], None] | None = None) -> None:
        self._specs: dict[str, ModelImporterSpec] = {}
        self._loader = loader

    def _ensure_loaded(self) -> None:
        if self._loader is not None:
            self._loader()

    def register(self, spec: ModelImporterSpec) -> ModelImporterSpec:
        if spec.name in self._specs:
            raise ImporterError(f"Importer spec {spec.name!r} is already registered.")
        self._specs[spec.name] = spec
        return spec

    def resolve(self, config: Mapping[str, object], *, full_model: bool) -> ModelImporterSpec:
        self._ensure_loaded()
        architectures = _configured_architectures(config)
        model_type = str(config.get("model_type", ""))
        matched = tuple(spec for spec in self.specs if spec.matches(config))
        if len(matched) > 1:
            explicit = tuple(spec for spec in matched if spec.architectures & architectures)
            # Some specialized checkpoints retain the backbone's model_type.
            if len(explicit) == 1 and model_type in explicit[0].shared_model_types:
                matched = explicit
        architectures = tuple(sorted(architectures))
        if not matched:
            raise ImporterError(
                f"FlagMega has no {'full-model' if full_model else 'layer'} importer for "
                f"architectures={architectures!r}, model_type={model_type!r}.")
        if len(matched) != 1:
            raise ImporterError(
                f"Importer dispatch is ambiguous for architectures={architectures!r}, "
                f"model_type={model_type!r}: {[value.name for value in matched]}.")
        spec = matched[0]
        if full_model and spec.import_model is None:
            raise ImporterError(
                f"Importer {spec.name!r} supports layer import but has no full-model importer.")
        return spec

    @property
    def specs(self) -> tuple[ModelImporterSpec, ...]:
        self._ensure_loaded()
        return tuple(self._specs[name] for name in sorted(self._specs))


_CHECKPOINT_COMPONENT_IDENTIFIERS: list[Callable[[object], dict[str, object]]] = []
_GGUF_ARCH_ADAPTERS: dict[str, tuple[Callable[[object], dict[str, object]], Callable[..., dict[str, str]]]] = {}
_IMPORTER_BOOTSTRAP_LOADER: Callable[[], None] | None = None


def set_importer_bootstrap_loader(loader: Callable[[], None]) -> None:
    """Register the lazy one-time loader that populates built-in model importers and hooks."""
    global _IMPORTER_BOOTSTRAP_LOADER
    _IMPORTER_BOOTSTRAP_LOADER = loader


def register_checkpoint_component_identifier(identifier: Callable[[object], dict[str, object]]) -> None:
    """Register a single-shard safetensors component identifier hook from a model slice."""
    if identifier not in _CHECKPOINT_COMPONENT_IDENTIFIERS:
        _CHECKPOINT_COMPONENT_IDENTIFIERS.append(identifier)


def identify_checkpoint_component(keys: object) -> dict[str, object]:
    """Identify a single-shard safetensors component config via registered model hooks."""
    if _IMPORTER_BOOTSTRAP_LOADER is not None:
        _IMPORTER_BOOTSTRAP_LOADER()
    for identifier in _CHECKPOINT_COMPONENT_IDENTIFIERS:
        result = identifier(keys)
        if result:
            return result
    return {}


def register_gguf_architecture_adapter(
    architecture: str,
    *,
    config_builder: Callable[[object], dict[str, object]],
    alias_builder: Callable[..., dict[str, str]],
) -> None:
    """Register GGUF config/alias hooks for a model-specific GGUF architecture."""
    _GGUF_ARCH_ADAPTERS[architecture] = (config_builder, alias_builder)


def gguf_architecture_adapter(
    architecture: str,
) -> tuple[Callable[[object], dict[str, object]], Callable[..., dict[str, str]]] | None:
    """Return registered ``(config_builder, alias_builder)`` for a GGUF architecture, if any."""
    if architecture not in _GGUF_ARCH_ADAPTERS and _IMPORTER_BOOTSTRAP_LOADER is not None:
        _IMPORTER_BOOTSTRAP_LOADER()
    return _GGUF_ARCH_ADAPTERS.get(architecture)


__all__ = [
    "LayerImporter",
    "ModelImporter",
    "ModelImporterRegistry",
    "ModelImporterSpec",
    "gguf_architecture_adapter",
    "identify_checkpoint_component",
    "register_checkpoint_component_identifier",
    "register_gguf_architecture_adapter",
    "set_importer_bootstrap_loader",
]
