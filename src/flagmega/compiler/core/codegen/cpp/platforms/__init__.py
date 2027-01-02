# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Discovery for C++ platforms that own their executable artifact binding."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, cast, runtime_checkable

from flagmega.contracts.codegen import ArtifactSectionRecord, ArtifactSectionSpec
from flagmega.errors import ArtifactError
from flagmega.ir.core.model import IRModule


@runtime_checkable
class CppArtifactPlatform(Protocol):
    """The C++ artifact lifecycle hooks for a target with a native package format."""

    supports_source_layout: bool
    requires_atomic_publish: bool

    def validate_operator_profile(self, mode: str, *, protocol: str | None) -> bool: ...

    def describe_package_abi(self, module: IRModule) -> Mapping[str, object]: ...

    def verify_package_abi(self, module: IRModule, data: Mapping[str, object]) -> None: ...

    def render_package(
        self, module: IRModule, destination: str | Path, *,
        cpp_max_registers: int | None, cpp_operator_profile: str | None,
    ) -> dict[str, object]: ...

    def extra_sections(self, codegen: dict[str, object]) -> tuple[ArtifactSectionSpec, ...]: ...

    def verify_manifest(
        self, manifest: Mapping[str, object], sections: Mapping[str, ArtifactSectionRecord],
    ) -> None: ...

    def verify_module_binding(self, manifest: Mapping[str, object], module: IRModule) -> None: ...

    def claims_section(self, name: str, section: ArtifactSectionRecord) -> bool: ...

    def claims_codegen(self, codegen: Mapping[str, object]) -> bool: ...


_ARTIFACT_PLATFORMS: dict[str, Callable[[], CppArtifactPlatform]] = {}


def register_artifact_platform(target: str, loader: Callable[[], CppArtifactPlatform]) -> None:
    if target in _ARTIFACT_PLATFORMS:
        raise ValueError(f"C++ artifact platform for {target!r} is already registered.")
    _ARTIFACT_PLATFORMS[target] = loader


def artifact_platform(target: str | None) -> CppArtifactPlatform | None:
    load = _ARTIFACT_PLATFORMS.get(target) if target is not None else None
    return None if load is None else load()


def verify_platform_manifest(
    manifest: Mapping[str, object], sections: Mapping[str, ArtifactSectionRecord],
) -> None:
    target = cast(str, manifest["target"])
    codegen = cast(Mapping[str, object], manifest["codegen"])
    for other_target, load in _ARTIFACT_PLATFORMS.items():
        if other_target == target:
            continue
        other = load()
        if other.claims_codegen(codegen) or any(other.claims_section(name, part) for name, part in sections.items()):
            raise ArtifactError(f"{other_target.upper()} device source sections require their native target.")
    platform = artifact_platform(target)
    if platform is not None:
        platform.verify_manifest(manifest, sections)
