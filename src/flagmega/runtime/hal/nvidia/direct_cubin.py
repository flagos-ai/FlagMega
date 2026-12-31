# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA Driver API (libcuda.so.1) cubin loader and launcher without Triton."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.nvidia.direct_cuda_driver import DirectCudaDriver as DirectCudaDriver
from flagmega.runtime.hal.nvidia.direct_cuda_driver import _CULaunchAttribute as _CULaunchAttribute
from flagmega.runtime.hal.nvidia.direct_cuda_driver import _CULaunchConfig as _CULaunchConfig
from flagmega.runtime.hal.nvidia.direct_cuda_driver import default_cuda_driver as default_cuda_driver

_CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK = 0

_CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1

_CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES = 3

_CU_FUNC_ATTRIBUTE_NUM_REGS = 4

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8

_CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED = 14

_CU_FUNC_CACHE_PREFER_SHARED = 1

_CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97

def supports_direct_param_types(params: Sequence[tuple[int, str]]) -> bool:
    """Return True when every kernel parameter type is supported by the direct launcher."""
    from flagmega.runtime.hal.nvidia.direct_cuda_driver import _SUPPORTED_SCALAR_CTYPES

    for _, ty in params:
        if isinstance(ty, str) and (ty.startswith("*") or ty in _SUPPORTED_SCALAR_CTYPES):
            continue
        return False
    return True

def direct_integer_parameter_fits(ty: str, value: object) -> bool:
    from flagmega.runtime.hal.nvidia.direct_cuda_driver import _INTEGER_PARAMETER_RANGES

    bounds = _INTEGER_PARAMETER_RANGES.get(ty)
    return bounds is None or isinstance(value, int) and bounds[0] <= value <= bounds[1]

def _extract_device_ptr(value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return int(value)
    getter = getattr(value, "data_ptr", None)
    if callable(getter):
        return int(getter())
    raise RuntimeContractError(
        f"Direct CUDA launch expected a tensor/pointer argument, got {type(value).__name__}."
    )

def _encode_scalar(ty: str, value: object) -> Any:
    if ty in ("i1", "u1"):
        return 1 if value else 0
    if ty == "fp16":
        return struct.unpack("<H", struct.pack("<e", float(value)))[0]
    if ty == "bf16":
        return struct.unpack("<I", struct.pack("<f", float(value)))[0] >> 16
    if ty in ("fp32", "fp64"):
        return float(value)
    integer = int(value)
    if not direct_integer_parameter_fits(ty, integer):
        raise RuntimeContractError(f"Direct CUDA launch argument {integer} is outside the range of {ty}.")
    return integer

def _make_slot(ty: str, value: object) -> ctypes._SimpleCData:
    from flagmega.runtime.hal.nvidia.direct_cuda_driver import _SUPPORTED_SCALAR_CTYPES

    if ty.startswith("*"):
        return ctypes.c_uint64(_extract_device_ptr(value))
    ctype = _SUPPORTED_SCALAR_CTYPES.get(ty)
    if ctype is None:
        raise RuntimeContractError(f"Unsupported direct CUDA launch parameter type {ty!r}.")
    return ctype(_encode_scalar(ty, value))

def _update_slot(slot: ctypes._SimpleCData, ty: str, value: object) -> None:
    if ty.startswith("*"):
        slot.value = _extract_device_ptr(value)
    else:
        slot.value = _encode_scalar(ty, value)

def _build_metadata_namespace(raw: Mapping[str, Any]) -> SimpleNamespace:
    data = dict(raw)
    target = data.get("target")
    if isinstance(target, Mapping):
        data["target"] = SimpleNamespace(**target)
    if "cluster_dims" in data and isinstance(data["cluster_dims"], list):
        data["cluster_dims"] = tuple(int(v) for v in data["cluster_dims"])
    return SimpleNamespace(**data)

class DirectCudaLaunchSession:
    """Pre-allocated parameter buffer and CUlaunchConfig bound to one PreparedKernel."""

    def __init__(
        self,
        driver: DirectCudaDriver,
        func_handle: int,
        metadata: SimpleNamespace,
        params: Sequence[tuple[int, str]],
        arguments: Sequence[object],
        dynamic_indices: Sequence[int],
        global_scratch: Any,
    ) -> None:
        from flagmega.runtime.hal.nvidia.direct_cuda_driver import (
            _CU_CLUSTER_SCHEDULING_POLICY_SPREAD,
            _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
            _CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE,
            _CU_LAUNCH_ATTRIBUTE_COOPERATIVE,
            _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
        )

        self._driver = driver
        self._func_handle = int(func_handle)
        self._num_ctas = max(1, int(getattr(metadata, "num_ctas", 1) or 1))
        cluster = tuple(int(v) for v in getattr(metadata, "cluster_dims", (1, 1, 1)))
        if len(cluster) != 3:
            cluster = (1, 1, 1)
        self._cluster_dims = cluster
        self._use_cluster = cluster[0] * cluster[1] * cluster[2] != 1

        dynamic_set = set(int(i) for i in dynamic_indices)
        slots: list[ctypes._SimpleCData] = []
        dynamic_updates: list[tuple[int, int, str]] = []
        for arg_index, ty in params:
            slot_idx = len(slots)
            slots.append(_make_slot(ty, arguments[arg_index]))
            if arg_index in dynamic_set:
                dynamic_updates.append((arg_index, slot_idx, ty))

        # Trailing compiler scratch arguments matching Triton's NVIDIA C launcher ABI.
        scratch_ptr = 0 if global_scratch is None else int(global_scratch.buffer.data_ptr())
        slots.append(ctypes.c_uint64(scratch_ptr))
        slots.append(ctypes.c_uint64(0))

        self._slots = slots
        self._dynamic_updates = tuple(dynamic_updates)
        self._param_ptrs = (ctypes.c_void_p * len(slots))(*(ctypes.addressof(s) for s in slots))

        attrs = (_CULaunchAttribute * 4)()
        num_attrs = 0
        if bool(getattr(metadata, "launch_pdl", False)):
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            attrs[num_attrs].value.i32 = 1
            num_attrs += 1
        if bool(getattr(metadata, "launch_cooperative_grid", False)):
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_COOPERATIVE
            attrs[num_attrs].value.i32 = 1
            num_attrs += 1
        if self._use_cluster:
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attrs[num_attrs].value.cluster_dim[0] = cluster[0]
            attrs[num_attrs].value.cluster_dim[1] = cluster[1]
            attrs[num_attrs].value.cluster_dim[2] = cluster[2]
            num_attrs += 1
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            attrs[num_attrs].value.i32 = _CU_CLUSTER_SCHEDULING_POLICY_SPREAD
            num_attrs += 1
        elif self._num_ctas != 1:
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attrs[num_attrs].value.cluster_dim[0] = self._num_ctas
            attrs[num_attrs].value.cluster_dim[1] = 1
            attrs[num_attrs].value.cluster_dim[2] = 1
            num_attrs += 1
            attrs[num_attrs].id = _CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE
            attrs[num_attrs].value.i32 = _CU_CLUSTER_SCHEDULING_POLICY_SPREAD
            num_attrs += 1

        self._attrs = attrs
        num_warps = int(getattr(metadata, "num_warps", 4))
        shared = int(getattr(metadata, "shared", 0))
        target = getattr(metadata, "target", None)
        warp_size = getattr(target, "warp_size", 32)
        if not isinstance(warp_size, int) or warp_size not in (32, 64):
            raise RuntimeContractError(f"Unsupported cubin warp size: {warp_size!r}")
        self._config = _CULaunchConfig(
            gridDimX=1,
            gridDimY=1,
            gridDimZ=1,
            blockDimX=warp_size * num_warps,
            blockDimY=1,
            blockDimZ=1,
            sharedMemBytes=shared,
            hStream=0,
            attrs=attrs,
            numAttrs=num_attrs,
        )

    def launch(self, arguments: Sequence[object], grid: tuple[int, int, int], stream_ptr: int) -> None:
        gx, gy, gz = int(grid[0]), int(grid[1]), int(grid[2])
        if gx * gy * gz <= 0:
            return
        for arg_index, slot_idx, ty in self._dynamic_updates:
            _update_slot(self._slots[slot_idx], ty, arguments[arg_index])
        cfg = self._config
        if self._use_cluster:
            cx, cy, cz = self._cluster_dims
            cfg.gridDimX = gx * self._num_ctas * cx
            cfg.gridDimY = gy * cy
            cfg.gridDimZ = gz * cz
        else:
            cfg.gridDimX = gx * self._num_ctas
            cfg.gridDimY = gy
            cfg.gridDimZ = gz
        cfg.hStream = int(stream_ptr)
        self._driver.launch_ex(cfg, self._func_handle, self._param_ptrs)

class DirectCudaCompiledKernel:
    """PreparedKernel-compatible cubin handle backed directly by libcuda.so.1."""

    is_direct_cubin = True

    def __init__(
        self,
        *,
        cubin_bytes: bytes,
        cubin_sha256: str,
        metadata: Mapping[str, Any],
        params: Sequence[tuple[int, str]],
        pointer_alignments: Mapping[int, int],
        device_index: int = 0,
        driver: DirectCudaDriver | None = None,
    ) -> None:
        self._cubin_bytes = cubin_bytes
        self._cubin_sha256 = str(cubin_sha256)
        self.metadata = _build_metadata_namespace(metadata)
        self.name = str(getattr(self.metadata, "name", ""))
        self.params = tuple((int(idx), str(ty)) for idx, ty in params)
        self.pointer_alignments = {int(k): int(v) for k, v in pointer_alignments.items()}
        self._device_index = int(device_index)
        self._driver = driver
        self._loaded = False
        self.module = 0
        self.function = 0
        self.n_regs = 0
        self.n_spills = 0
        self.n_max_threads = 0

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        driver = self._driver if self._driver is not None else default_cuda_driver()
        self._driver = driver
        cluster = tuple(int(v) for v in getattr(self.metadata, "cluster_dims", (1, 1, 1)))
        cluster_size = cluster[0] * cluster[1] * cluster[2] if len(cluster) == 3 else 1
        num_ctas = int(getattr(self.metadata, "num_ctas", 1) or 1)
        cached = driver.load_binary(
            self._cubin_bytes,
            self.name,
            cubin_sha256=self._cubin_sha256,
            shared=int(getattr(self.metadata, "shared", 0)),
            device_index=self._device_index,
            non_portable_cluster=(num_ctas == 16 or cluster_size == 16),
        )
        self.module, self.function, self.n_regs, self.n_spills, self.n_max_threads = cached
        self._loaded = True

    @property
    def run(self) -> DirectCudaCompiledKernel:
        """Materialize CUmodule/CUfunction and resource counters (matches Triton CompiledKernel)."""
        self._ensure_loaded()
        return self

    def bind_session(
        self,
        arguments: Sequence[object],
        dynamic_indices: Sequence[int],
        global_scratch: Any,
    ) -> DirectCudaLaunchSession:
        self._ensure_loaded()
        assert self._driver is not None
        return DirectCudaLaunchSession(
            self._driver,
            self.function,
            self.metadata,
            self.params,
            arguments,
            dynamic_indices,
            global_scratch,
        )

__all__ = [
    "DirectCudaCompiledKernel",
    "DirectCudaDriver",
    "DirectCudaLaunchSession",
    "default_cuda_driver",
    "supports_direct_param_types",
]
