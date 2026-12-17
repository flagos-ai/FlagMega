# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose device HALs and executable package adapters."""

from functools import lru_cache
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.runtime.backends.cpp_runtime import create_cpp_tir_runtime
from flagmega.runtime.backends.elementwise_runtime import GeneratedAddModule, GeneratedElementwiseModule
from flagmega.runtime.backends.triton_runtime import create_triton_tir_runtime
from flagmega.runtime.hal import builtin_device_hals
from flagmega.runtime.hal.base import DeviceHal
from flagmega.runtime.loader import load_with_registry
from flagmega.runtime.registry import RuntimePackageRegistry, package_registry


class RuntimeHost:
    def __init__(self) -> None:
        self.hals: list[DeviceHal] = []
        self.packages = RuntimePackageRegistry()

    @classmethod
    def create_default(cls, *, packages: RuntimePackageRegistry | None = None) -> "RuntimeHost":
        host = cls()
        if packages is not None:
            host.packages = packages
        for hal in builtin_device_hals():
            host.register_hal(hal)
        host.packages.register("tir_call_graph/v1", "*", create_triton_tir_runtime,
                               configure_host=True, supports_specializations=True)
        for pattern in ("nvidia-*", "iluvatar-*"):
            host.packages.register("tir_call_graph_cpp/v1", pattern, create_cpp_tir_runtime,
                                   configure_host=True, python_source=False)
        for pattern in ("nvidia-sm90", "nvidia-sm120", "iluvatar-*", "ascend-*"):
            host.packages.register("elementwise_add/v1", pattern, GeneratedAddModule, configure_host=True)
            host.packages.register("elementwise/v2", pattern, GeneratedElementwiseModule, configure_host=True)
        return host

    def register_hal(self, hal: DeviceHal) -> None:
        self.hals.append(hal)

    def resolve_hal(self, target: str) -> DeviceHal:
        for hal in reversed(self.hals):
            if hal.supports_target(target):
                return hal
        raise ArtifactError(f"Runtime has no device HAL for target {target!r}.")

    def load(self, path: str | Path, *, device: str | None = None, **kwargs):
        return load_with_registry(path, self.packages, self.resolve_hal, device=device, **kwargs)


@lru_cache(maxsize=1)
def default_runtime_host() -> RuntimeHost:
    return RuntimeHost.create_default(packages=package_registry)
