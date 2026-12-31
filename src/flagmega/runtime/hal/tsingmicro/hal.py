# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TsingMicro TX81 device validation and launch contract."""

from __future__ import annotations

import os
from contextlib import suppress
from dataclasses import replace

from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.runtime.hal.base import BaseDeviceHal, DeviceProperties

_SHARED_MEMORY_BYTES = 1024 * 1024 * 3 - 0x10000 - 0x10000
_REGISTERS_PER_THREAD = 256
_MAX_THREADS = 1024
_DTYPE_ITEMSIZE = {
    "bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
    "bfloat16": 2, "float16": 2, "float32": 4, "float64": 8, "float8_e4m3fn": 1,
}


def _txda_tile_count(properties) -> int:
    """Usable TX81 tiles reported by the FlagTree driver (16 for the 4x4 tile chip)."""
    count = int(getattr(properties, "multi_processor_count", 0) or 0)
    return count if count > 0 else 1


def _device_index(torch, device) -> int:
    index = torch.device(device).index if device is not None else None
    return torch.txda.current_device() if index is None else index


class TsingmicroDeviceHal(BaseDeviceHal):
    platform = "tsingmicro"
    device_type = "txda"
    stream_attr = "txda_stream"
    graph_class_name = "TXDAGraph"
    event_clock_label = "TXDA"
    shared_memory_limits = {"tsingmicro-tx81": _SHARED_MEMORY_BYTES}
    warp_size = 16
    source_root_dtypes = _DTYPE_ITEMSIZE

    def supports_target(self, target):
        return target.startswith("tsingmicro-")

    def prepare_process_environment(self, target):
        del target
        # TX81 precision-mode=0 loses integer address precision in LinalgToMK.
        os.environ.setdefault("PRECISION_MODE", "2")
        with suppress(ImportError):
            import torch_txda  # noqa: F401

    def validate_device(self, torch, device, target):
        self.prepare_process_environment(target)
        if not self.supports_target(target):
            raise RuntimeContractError(f"Unsupported executable FlagMega target {target!r}.")
        if str(device).partition(":")[0] != "txda":
            raise RuntimeContractError(
                f"Executable target {target!r} requires a TXDA device, got {device!r}."
            )
        namespace = self.device_namespace(torch)
        if namespace is None or not namespace.is_available():
            raise RuntimeContractError(f"Executable target {target!r} requires a visible TXDA device.")

    def query_device_properties(self, device, target):
        self.prepare_process_environment(target)
        import torch

        namespace = self.device_namespace(torch)
        index = _device_index(torch, device)
        props = namespace.get_device_properties(index)
        return DeviceProperties(
            self.platform, index, _txda_tile_count(props), self.warp_size,
            (1, 0), self.shared_memory_capacity(target),
            max_threads_per_sm=_MAX_THREADS, max_blocks_per_sm=1, joint_warpgroup_warps=1,
        )

    def build_resource_contract(self, codegen, target, *, capability_snapshot=None,
                                requires_grid_wide_sync=False, device=None, diagnostic_resources=None):
        if requires_grid_wide_sync:
            raise RuntimeContractError(
                "TX81 runtime does not support the GPU grid-wide barrier ABI."
            )
        contract = super().build_resource_contract(
            codegen, target, capability_snapshot=capability_snapshot,
            requires_grid_wide_sync=requires_grid_wide_sync, device=device,
            diagnostic_resources=diagnostic_resources,
        )
        self.prepare_process_environment(target)
        import torch

        if not getattr(torch, "txda", None):
            raise ArtifactError("Artifact target tsingmicro-tx81 requires torch.txda.")
        index = _device_index(torch, device)
        actual_tiles = _txda_tile_count(torch.txda.get_device_properties(index))
        return replace(
            contract,
            compute_num_warps=int(codegen["num_warps"]),
            resident_blocks_per_sm=1,
            registers_per_thread_limit=_REGISTERS_PER_THREAD,
            register_file_capacity_per_sm=_REGISTERS_PER_THREAD * _MAX_THREADS,
            shared_memory_capacity_bytes=_SHARED_MEMORY_BYTES,
            warp_size=self.warp_size,
            requires_grid_wide_sync=False,
            cooperative_launch_admission=False,
            available_sm_count=actual_tiles,
            reports_ptxas_resource_fields=False,
            forbid_spills=False,
            uses_gpu_occupancy=True,
            allow_missing_distributed_runtime=True,
        )

    def verify_joint_dag_device(self, device, target):
        raise RuntimeContractError(
            f"Concurrent kernel programs require a supported NVIDIA target, got {target!r}."
        )

    def materialize_source_roots(self, torch, pool_values, views):
        from flagmega.abi.platforms.tsingmicro.typed_pool_views import materialize_source_roots

        return materialize_source_roots(torch, pool_values, views)
