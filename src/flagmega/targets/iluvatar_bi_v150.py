# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 (COREX) physical target for FlagMega."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from flagmega.contracts.target import ModuleProfile
from flagmega.contracts.tir_backend import default_tir_backend
from flagmega.errors import CodegenError as CodegenError
from flagmega.errors import IRSchemaError
from flagmega.ir import Placement
from flagmega.targets.ftt_options import FttTargetOptions
from flagmega.targets.nvidia.machine import NvidiaSm90Machine
from flagmega.targets.pyftt import PyFttTarget


@dataclass(frozen=True)
class IluvatarTargetConfig:
    """QKV implementation geometry and preference for one BI-V150 compile."""

    qkv_pipeline_stages: int = 2
    qkv_block_n: int = 32
    enable_qkv_pipeline: bool = False

    def __post_init__(self) -> None:
        if type(self.qkv_pipeline_stages) is not int or self.qkv_pipeline_stages not in {2, 4}:
            raise ValueError(
                "FLAGMEGA_QKV_PIPELINE_STAGES must be 2 or 4; "
                "COREX shared layouts require a power-of-two stage extent"
            )
        if type(self.qkv_block_n) is not int or self.qkv_block_n not in {16, 32, 64}:
            raise ValueError("FLAGMEGA_QKV_BLOCK_N must be 16, 32, or 64")
        if type(self.enable_qkv_pipeline) is not bool:
            raise ValueError("IluvatarTargetConfig.enable_qkv_pipeline must be a bool")

    @classmethod
    def from_env_or_defaults(cls, env: Mapping[str, str] | None = None) -> IluvatarTargetConfig:
        source = os.environ if env is None else env
        return cls(
            qkv_pipeline_stages=int(source.get("FLAGMEGA_QKV_PIPELINE_STAGES", "2")),
            qkv_block_n=int(source.get("FLAGMEGA_QKV_BLOCK_N", "32")),
            enable_qkv_pipeline=source.get("FLAGMEGA_QKV_PIPELINE") == "1",
        )


def corex_triton_implementation_model(*, config: IluvatarTargetConfig | None = None):
    active = IluvatarTargetConfig.from_env_or_defaults() if config is None else config
    return default_tir_backend().catalog("corex", IluvatarBiV150Capability(), active)


@dataclass(frozen=True)
class IluvatarBiV150Capability:
    """The capabilities exposed by the BI-V150 COREX compiler/runtime."""

    compute_capability: tuple[int, int] = (7, 1)
    warp_size: int = 64
    max_threads_per_block: int = 4096
    max_threads_per_sm: int = 8192
    max_registers_per_sm: int = 262144
    max_shared_memory_bytes: int = 131072
    supports_fp8_mma: bool = False
    supports_fp8: bool = True
    supports_async_copy: bool = True
    supports_flat_sme_count_wait: bool = True
    supports_cooperative_grid: bool = True
    supports_tma: bool = True
    supports_warp_specialize: bool = True
    supports_grid_sync: bool = True
    supports_mma_v3: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "compute_capability", tuple(self.compute_capability))
        if self.compute_capability != (7, 1):
            raise IRSchemaError("IluvatarBiV150Capability requires compute capability (7, 1).")
        for name in ("warp_size", "max_threads_per_block", "max_threads_per_sm",
                     "max_registers_per_sm", "max_shared_memory_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"IluvatarBiV150Capability {name} must be positive.")
        if self.max_threads_per_block > self.max_threads_per_sm:
            raise IRSchemaError("BI-V150 max_threads_per_block cannot exceed max_threads_per_sm.")
        for name in ("supports_fp8_mma", "supports_fp8", "supports_async_copy",
                     "supports_cooperative_grid", "supports_tma", "supports_warp_specialize",
                     "supports_grid_sync", "supports_mma_v3"):
            if type(getattr(self, name)) is not bool:
                raise IRSchemaError(f"IluvatarBiV150Capability {name} must be bool.")

    @property
    def features(self) -> frozenset[str]:
        values = {"fp8"} if self.supports_fp8 else set()
        for enabled, name in (
            (self.supports_fp8_mma, "fp8_mma"),
            (self.supports_async_copy, "async_copy"),
            (self.supports_cooperative_grid, "cooperative_grid"),
            (self.supports_tma, "tma"),
            (self.supports_warp_specialize, "warp_specialize"),
            (self.supports_grid_sync, "grid_sync"),
            (self.supports_mma_v3, "mma_v3"),
        ):
            if enabled:
                values.add(name)
        return frozenset(values)

    def missing(self, requirements: Iterable[object]) -> tuple[str, ...]:
        return tuple(sorted({str(value) for value in requirements} - self.features))

    def supports(self, requirements: Iterable[object]) -> bool:
        return not self.missing(requirements)

    def to_data(self) -> dict[str, object]:
        return {
            "schema": "flagmega.iluvatar-bi-v150-capability/v1",
            "compute_capability": list(self.compute_capability),
            "warp_size": self.warp_size,
            "max_threads_per_block": self.max_threads_per_block,
            "max_threads_per_sm": self.max_threads_per_sm,
            "max_registers_per_sm": self.max_registers_per_sm,
            "max_shared_memory_bytes": self.max_shared_memory_bytes,
            "supports_fp8_mma": self.supports_fp8_mma,
            "supports_fp8": self.supports_fp8,
            "supports_async_copy": self.supports_async_copy,
            "supports_cooperative_grid": self.supports_cooperative_grid,
            "supports_tma": self.supports_tma,
            "supports_warp_specialize": self.supports_warp_specialize,
            "supports_grid_sync": self.supports_grid_sync,
            "supports_mma_v3": self.supports_mma_v3,
        }

    def to_snapshot(self) -> dict[str, object]:
        return self.to_data()

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> IluvatarBiV150Capability:
        if data.get("schema") != "flagmega.iluvatar-bi-v150-capability/v1":
            raise IRSchemaError(f"Unsupported BI-V150 capability schema {data.get('schema')!r}.")
        return cls(
            compute_capability=tuple(data["compute_capability"]),
            warp_size=data["warp_size"],
            max_threads_per_block=data["max_threads_per_block"],
            max_threads_per_sm=data["max_threads_per_sm"],
            max_registers_per_sm=data["max_registers_per_sm"],
            max_shared_memory_bytes=data["max_shared_memory_bytes"],
            supports_fp8_mma=data["supports_fp8_mma"],
            supports_fp8=data["supports_fp8"],
            supports_async_copy=data["supports_async_copy"],
            supports_cooperative_grid=data["supports_cooperative_grid"],
            supports_tma=data["supports_tma"],
            supports_warp_specialize=data["supports_warp_specialize"],
            supports_grid_sync=data["supports_grid_sync"],
            supports_mma_v3=data["supports_mma_v3"],
        )


class IluvatarBiV150Machine(NvidiaSm90Machine):
    """Physical services shared with Triton templates, tuned for one BI-V150."""

    name = "iluvatar-bi-v150"
    policy_version = "iluvatar-bi-v150-machine/v1"
    codegen_platform = "corex"
    codegen_architecture = "bi_v150"

    def __init__(
        self, capability: IluvatarBiV150Capability | None = None, *,
        config: IluvatarTargetConfig | None = None, implementation_model=None,
    ):
        self.config = config or IluvatarTargetConfig()
        self.capability = capability or IluvatarBiV150Capability()
        if implementation_model is not None:
            from flagmega.targets.nvidia.shared_layout import verify_shared_workspaces
            verify_shared_workspaces(implementation_model)
        self._implementation_model = implementation_model

    def triton_implementation_model(self, supplied=None):
        # A caller-supplied model takes precedence over the machine's own, then
        # the Corex default; no extra invariants here, so it is returned as-is.
        return (
            supplied
            or self._implementation_model
            or corex_triton_implementation_model(config=self.config)
        )

    def default_ftt_options(self) -> FttTargetOptions:
        return FttTargetOptions(
            placements=(Placement((4, 4), "yx", "bb"),),
            vector_lane_bytes=16,
            vector_max_axes=1,
            packing_vector_bytes=16,
            packing_k_pack=2,
        )

    def distributed_operation_cost_model(self):
        from flagmega.passes.auto_distributed.operation_cost import DistributedOperationCostModel
        return DistributedOperationCostModel(
            block_local_read_bytes_per_cycle=512,
            block_local_write_bytes_per_cycle=512,
            block_local_latency_cycles=20,
            elementwise_elements_per_cycle=64,
            simt_fma_per_cycle=64,
            tensor_core_mac_per_cycle=512,
            dp4a_mac_per_cycle=256,
            inter_chip_read_bytes_per_cycle=64,
            inter_chip_write_bytes_per_cycle=64,
            inter_chip_collective_latency_cycles=12000,
            chip_global_read_bytes_per_cycle=512,
            chip_global_write_bytes_per_cycle=512,
            chip_global_latency_cycles=300,
            block_synchronization_cycles=25,
            grid_synchronization_cycles=2200,
            identity="iluvatar.bi-v150-target-op-cost/v1",
        )


class _IluvatarTargetConfiguration:
    def with_config(self, config: IluvatarTargetConfig):
        target = type(self)(
            self.machine.capability,
            config=config,
            options=self.options,
            vectorization_policy=self.vectorization_policy,
            distribution_policy=self.distribution_policy,
            selection_policy=self.selection_policy,
            bufferization_policy=self.bufferization_policy,
            packing_policy=self.packing_policy,
            tir_selection_policy=self.tir_selection_policy,
            tir_lowering_policy=self.tir_lowering_policy,
            microkernel_selection_policy=self.microkernel_selection_policy,
            triton_implementation_model=(
                self.triton_implementation_model if self._explicit_implementation_model else None
            ),
        )
        if hasattr(self, "codegen_backend"):
            target.codegen_backend = self.codegen_backend
        return target

    def for_profile(self, profile: ModuleProfile):
        if self._explicit_config or self._explicit_implementation_model:
            return self
        config = IluvatarTargetConfig.from_env_or_defaults()
        return self.with_config(config) if config != self.machine.config else self


class IluvatarBiV150Target(_IluvatarTargetConfiguration, PyFttTarget):
    """FlagMega PyFTT target selecting COREX-compatible Triton kernels."""

    name = "iluvatar-bi-v150"
    policy_version = "pyftt-iluvatar-bi-v150/v1"

    def __init__(
        self, capability: IluvatarBiV150Capability | None = None, *,
        options: FttTargetOptions | None = None,
        config: IluvatarTargetConfig | None = None, triton_implementation_model=None,
        module_profile: ModuleProfile | None = None, **kwargs,
    ):
        self._explicit_config = config is not None
        self._explicit_implementation_model = triton_implementation_model is not None
        if module_profile is not None and config is None:
            config = IluvatarTargetConfig.from_env_or_defaults()
        machine = IluvatarBiV150Machine(capability, config=config, implementation_model=triton_implementation_model)
        super().__init__(machine, target_name=self.name, policy_version=self.policy_version,
                         options=options or machine.default_ftt_options(),
                         triton_implementation_model=triton_implementation_model, **kwargs)


__all__ = [
    "IluvatarBiV150Capability",
    "IluvatarBiV150Machine",
    "IluvatarBiV150Target",
    "IluvatarTargetConfig",
    "corex_triton_implementation_model",
]
