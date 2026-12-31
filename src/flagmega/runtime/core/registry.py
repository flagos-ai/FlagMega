# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit generated-package adapter and artifact-package loader registries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.errors import ArtifactError

RuntimeFactory = Callable[[Path, dict[str, object], object, object], object]
PackageLoader = Callable[..., object]


@dataclass(frozen=True)
class RuntimePackageSpec:
    kind: str
    target: str
    factory: RuntimeFactory
    configure_host: bool = False
    python_source: bool = True
    supports_specializations: bool = False

    def __post_init__(self) -> None:
        if not self.kind or "/" not in self.kind:
            raise ArtifactError(f"Runtime package kind must be versioned, got {self.kind!r}.")
        if not self.target:
            raise ArtifactError("Runtime package target must be non-empty.")
        if not callable(self.factory):
            raise ArtifactError("Runtime package factory must be callable.")


class RuntimePackageRegistry:
    """Maps a versioned codegen package and target to one runtime adapter."""

    def __init__(self) -> None:
        self._specs: dict[tuple[str, str], RuntimePackageSpec] = {}

    def register(
        self, kind: str, target: str, factory: RuntimeFactory, *,
        configure_host: bool = False, python_source: bool = True, supports_specializations: bool = False,
    ) -> RuntimePackageSpec:
        spec = RuntimePackageSpec(str(kind), str(target), factory,
                                  configure_host, python_source, supports_specializations)
        key = (spec.kind, spec.target)
        if key in self._specs:
            raise ArtifactError(
                f"Runtime package adapter {spec.kind!r} for {spec.target!r} is already registered.")
        self._specs[key] = spec
        return spec

    def resolve(self, kind: str, target: str) -> RuntimePackageSpec:
        key = (str(kind), str(target))
        exact = self._specs.get(key)
        if exact is not None:
            return exact
        matches = [spec for spec in self._specs.values()
                   if spec.kind == key[0] and fnmatchcase(key[1], spec.target)]
        if matches:
            specificity = max(len(spec.target.rstrip("*")) for spec in matches)
            best = [spec for spec in matches if len(spec.target.rstrip("*")) == specificity]
            if len(best) != 1:
                raise ArtifactError(f"Ambiguous runtime package adapter for {kind!r} on {target!r}.")
            return best[0]
        available = [{"kind": spec.kind, "target": spec.target} for spec in self.specs]
        raise ArtifactError(
            f"Runtime has no adapter for package {kind!r} on target {target!r}; available adapters: {available}.")

    def create(
        self,
        kind: str,
        target: str,
        artifact: Path,
        manifest: dict[str, object],
        ir_module: object,
        kernel: object,
    ) -> object:
        return self.resolve(kind, target).factory(artifact, manifest, ir_module, kernel)

    @property
    def specs(self) -> tuple[RuntimePackageSpec, ...]:
        return tuple(sorted(self._specs.values(), key=lambda value: (value.target, value.kind)))


_PACKAGE_LOADERS: dict[type, PackageLoader] = {}
_BUILTIN_LOADERS_REGISTERED = False


def register_package_loader(package_type: type, loader: PackageLoader) -> None:
    _PACKAGE_LOADERS[package_type] = loader


def _ensure_builtin_package_loaders() -> None:
    global _BUILTIN_LOADERS_REGISTERED
    if _BUILTIN_LOADERS_REGISTERED:
        return
    _BUILTIN_LOADERS_REGISTERED = True
    from flagmega.runtime.host_staged.loader import register_host_staged_loaders
    from flagmega.runtime.programs.multi_bucket_loader import register_multi_bucket_loader

    register_multi_bucket_loader()
    register_host_staged_loaders()


def resolve_package_loader(package: object) -> PackageLoader | None:
    _ensure_builtin_package_loaders()
    for package_type, loader in _PACKAGE_LOADERS.items():
        if isinstance(package, package_type):
            return loader
    return None


package_registry = RuntimePackageRegistry()


__all__ = [
    "PackageLoader",
    "RuntimeFactory",
    "RuntimePackageRegistry",
    "RuntimePackageSpec",
    "package_registry",
    "register_package_loader",
    "resolve_package_loader",
]
