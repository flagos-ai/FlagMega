# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compose device HALs and executable package adapters."""

from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.runtime.backends.cpp.platforms.hexagon.runtime import HexagonCallGraphRuntime, create_hexagon_runtime
from flagmega.runtime.backends.cpp.platforms.spacemit.k3.runtime import (
    SpacemitK3CallGraphRuntime,
    create_spacemit_k3_runtime,
)
from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime, create_cpp_tir_runtime
from flagmega.runtime.backends.triton.runtime import TritonCallGraphRuntime, create_triton_tir_runtime
from flagmega.runtime.core.loader import load_with_registry
from flagmega.runtime.core.registry import RuntimePackageRegistry, package_registry
from flagmega.runtime.hal import builtin_device_hals
from flagmega.runtime.hal.base import DeviceHal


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
        host.packages.register("multi_bucket.tir_call_graph/v1", "*", TritonCallGraphRuntime,
                               configure_host=True, supports_specializations=True)
        for pattern in ("nvidia-*", "iluvatar-*", "amd-*"):
            host.packages.register("tir_call_graph_cpp/v1", pattern, create_cpp_tir_runtime,
                                   configure_host=True, python_source=False)
            host.packages.register("multi_bucket.tir_call_graph_cpp/v1", pattern, CppCallGraphRuntime,
                                   configure_host=True, python_source=False)
        # The CPU target's package is a host shared library; its device handling
        # lives inside the adapter, so it needs no host HAL configuration.
        host.packages.register("tir_call_graph_cpp/v1", "cpu-aarch64", create_cpp_tir_runtime,
                               python_source=False)
        host.packages.register("tir_call_graph_cpp/v1", "spacemit-*", create_spacemit_k3_runtime,
                               configure_host=True, python_source=False)
        host.packages.register("multi_bucket.tir_call_graph_cpp/v1", "spacemit-*", SpacemitK3CallGraphRuntime,
                               configure_host=True, python_source=False)
        host.packages.register("tir_call_graph_cpp/v1", "hexagon-*", create_hexagon_runtime,
                               configure_host=True, python_source=False)
        host.packages.register("multi_bucket.tir_call_graph_cpp/v1", "hexagon-*", HexagonCallGraphRuntime,
                               configure_host=True, python_source=False)
        return host

    def register_hal(self, hal: DeviceHal) -> None:
        self.hals.append(hal)

    def resolve_hal(self, target: str) -> DeviceHal:
        for hal in reversed(self.hals):
            if hal.supports_target(target):
                return hal
        raise ArtifactError(f"Runtime has no device HAL for target {target!r}.")

    def triton_helper_family(self, name):
        """Resolve a compiler-owned helper only on the optional JIT path."""
        if name == "prefill_clock":
            from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120 import prefill_clock

            return prefill_clock
        if name == "q8_dequant":
            from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120 import q8_dequant

            return q8_dequant
        if name == "verify_state":
            from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120 import verify_state

            return verify_state
        if name == "dflash2":
            from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.dflash2 import (
                dyn_conv2,
                gemm_m8,
                ring_attn,
                selector,
            )

            return dyn_conv2, gemm_m8, ring_attn, selector
        raise ArtifactError(f"Unknown Triton helper family {name!r}.")

    def load(self, path: str | Path, *, device: str | None = None, **kwargs):
        runtime = load_with_registry(path, self.packages, self.resolve_hal, device=device, **kwargs)
        return runtime


_default_host = RuntimeHost.create_default(packages=package_registry)


def default_runtime_host() -> RuntimeHost:
    return _default_host
