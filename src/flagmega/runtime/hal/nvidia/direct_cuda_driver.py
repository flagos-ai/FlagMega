# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA driver bindings and cubin function loading."""

from __future__ import annotations

import ctypes
import threading
from typing import Any

from flagmega.errors import RuntimeContractError

_CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 2

_CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4

_CU_LAUNCH_ATTRIBUTE_CLUSTER_SCHEDULING_POLICY_PREFERENCE = 5

_CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6

_CU_CLUSTER_SCHEDULING_POLICY_SPREAD = 1

_SUPPORTED_SCALAR_CTYPES: dict[str, type[ctypes._SimpleCData]] = {
    "i1": ctypes.c_int8,
    "i8": ctypes.c_int8,
    "i16": ctypes.c_int16,
    "i32": ctypes.c_int32,
    "i64": ctypes.c_int64,
    "u1": ctypes.c_uint8,
    "u8": ctypes.c_uint8,
    "u16": ctypes.c_uint16,
    "u32": ctypes.c_uint32,
    "u64": ctypes.c_uint64,
    "fp16": ctypes.c_uint16,
    "bf16": ctypes.c_uint16,
    "fp32": ctypes.c_float,
    "fp64": ctypes.c_double,
}

_INTEGER_PARAMETER_RANGES = {
    "i1": (0, 1),
    "u1": (0, 1),
    **{f"i{bits}": (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) for bits in (8, 16, 32, 64)},
    **{f"u{bits}": (0, (1 << bits) - 1) for bits in (8, 16, 32, 64)},
}

class _CULaunchAttributeValue(ctypes.Union):
    _fields_ = (
        ("raw", ctypes.c_uint64 * 8),
        ("i32", ctypes.c_int),
        ("cluster_dim", ctypes.c_uint32 * 3),
    )

class _CULaunchAttribute(ctypes.Structure):
    _fields_ = (
        ("id", ctypes.c_int),
        ("_pad", ctypes.c_uint32),
        ("value", _CULaunchAttributeValue),
    )

class _CULaunchConfig(ctypes.Structure):
    _fields_ = (
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(_CULaunchAttribute)),
        ("numAttrs", ctypes.c_uint32),
    )

class DirectCudaDriver:
    """Minimal libcuda.so.1 binding for loading and launching cubins without Triton."""

    def __init__(self, library: Any | None = None) -> None:
        if library is None:
            try:
                library = ctypes.CDLL("libcuda.so.1")
            except OSError as error:
                raise RuntimeContractError(
                    "NVIDIA CUDA driver library (libcuda.so.1) is unavailable for direct cubin launch."
                ) from error
        self._lib = library
        self._loaded_modules: dict[tuple[int, str], int] = {}
        self._loaded_entries: dict[tuple[int, str, str, int, bool], tuple[int, int, int, int, int]] = {}
        self._bind_symbols()

    def _bind_symbols(self) -> None:
        lib = self._lib
        self._cuCtxGetCurrent = lib.cuCtxGetCurrent
        self._cuCtxGetCurrent.argtypes = (ctypes.POINTER(ctypes.c_void_p),)
        self._cuCtxGetCurrent.restype = ctypes.c_int

        self._cuDevicePrimaryCtxRetain = lib.cuDevicePrimaryCtxRetain
        self._cuDevicePrimaryCtxRetain.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_int)
        self._cuDevicePrimaryCtxRetain.restype = ctypes.c_int

        self._cuCtxSetCurrent = lib.cuCtxSetCurrent
        self._cuCtxSetCurrent.argtypes = (ctypes.c_void_p,)
        self._cuCtxSetCurrent.restype = ctypes.c_int

        self._cuModuleLoadData = lib.cuModuleLoadData
        self._cuModuleLoadData.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p)
        self._cuModuleLoadData.restype = ctypes.c_int

        self._cuModuleGetFunction = lib.cuModuleGetFunction
        self._cuModuleGetFunction.argtypes = (
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        )
        self._cuModuleGetFunction.restype = ctypes.c_int

        self._cuFuncGetAttribute = lib.cuFuncGetAttribute
        self._cuFuncGetAttribute.argtypes = (
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_void_p,
        )
        self._cuFuncGetAttribute.restype = ctypes.c_int

        self._cuFuncSetAttribute = lib.cuFuncSetAttribute
        self._cuFuncSetAttribute.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
        self._cuFuncSetAttribute.restype = ctypes.c_int

        self._cuFuncSetCacheConfig = lib.cuFuncSetCacheConfig
        self._cuFuncSetCacheConfig.argtypes = (ctypes.c_void_p, ctypes.c_int)
        self._cuFuncSetCacheConfig.restype = ctypes.c_int

        self._cuDeviceGetAttribute = lib.cuDeviceGetAttribute
        self._cuDeviceGetAttribute.argtypes = (
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
        )
        self._cuDeviceGetAttribute.restype = ctypes.c_int

        self._cuLaunchKernelEx = lib.cuLaunchKernelEx
        self._cuLaunchKernelEx.argtypes = (
            ctypes.POINTER(_CULaunchConfig),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        )
        self._cuLaunchKernelEx.restype = ctypes.c_int

        self._cuGetErrorString = getattr(lib, "cuGetErrorString", None)
        if self._cuGetErrorString is not None:
            self._cuGetErrorString.argtypes = (ctypes.c_int, ctypes.POINTER(ctypes.c_char_p))
            self._cuGetErrorString.restype = ctypes.c_int

    def _error_text(self, code: int) -> str:
        if self._cuGetErrorString is not None:
            msg = ctypes.c_char_p()
            if self._cuGetErrorString(int(code), ctypes.byref(msg)) == 0 and msg.value:
                return msg.value.decode(errors="replace")
        return f"CUDA error {code}"

    def _check(self, status: int, op: str) -> None:
        if status != 0:
            raise RuntimeContractError(f"Direct CUDA {op} failed: {self._error_text(int(status))}.")

    def ensure_context(self, device_index: int) -> int:
        ctx = ctypes.c_void_p()
        self._check(self._cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if not ctx.value:
            self._check(
                self._cuDevicePrimaryCtxRetain(ctypes.byref(ctx), int(device_index)),
                "cuDevicePrimaryCtxRetain",
            )
            self._check(self._cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
        return int(ctx.value)

    def load_binary(
        self,
        cubin_bytes: bytes,
        entry_name: str,
        *,
        cubin_sha256: str,
        shared: int,
        device_index: int,
        non_portable_cluster: bool = False,
    ) -> tuple[int, int, int, int, int]:
        context = self.ensure_context(device_index)
        module_key = (context, cubin_sha256)
        entry_key = (*module_key, entry_name, shared, non_portable_cluster)
        with _DRIVER_LOCK:
            if entry_key not in self._loaded_entries:
                module = self._loaded_modules.get(module_key)
                if module is None:
                    mod = ctypes.c_void_p()
                    buf = ctypes.create_string_buffer(cubin_bytes, len(cubin_bytes))
                    self._check(self._cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p)),
                                "cuModuleLoadData")
                    module = self._loaded_modules[module_key] = int(mod.value)
                self._loaded_entries[entry_key] = self._load_function(
                    module, entry_name, shared, device_index, non_portable_cluster,
                )
            return self._loaded_entries[entry_key]

    def _load_function(self, module, entry_name, shared, device_index, non_portable_cluster):
        from flagmega.runtime.hal.nvidia.direct_cubin import (
            _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
            _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
            _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            _CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED,
            _CU_FUNC_ATTRIBUTE_NUM_REGS,
            _CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
            _CU_FUNC_CACHE_PREFER_SHARED,
        )

        mod = ctypes.c_void_p(module)
        func = ctypes.c_void_p()
        self._check(
            self._cuModuleGetFunction(ctypes.byref(func), mod, entry_name.encode("utf-8")),
            f"cuModuleGetFunction({entry_name!r})",
        )

        n_regs = ctypes.c_int(0)
        local_bytes = ctypes.c_int(0)
        n_max_threads = ctypes.c_int(0)
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(n_regs), _CU_FUNC_ATTRIBUTE_NUM_REGS, func),
            "cuFuncGetAttribute(NUM_REGS)",
        )
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(local_bytes), _CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func),
            "cuFuncGetAttribute(LOCAL_SIZE_BYTES)",
        )
        self._check(
            self._cuFuncGetAttribute(ctypes.byref(n_max_threads), _CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func),
            "cuFuncGetAttribute(MAX_THREADS_PER_BLOCK)",
        )

        shared_optin = ctypes.c_int(0)
        self._check(
            self._cuDeviceGetAttribute(
                ctypes.byref(shared_optin),
                _CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                int(device_index),
            ),
            "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)",
        )
        if shared > 49152 and shared_optin.value > 49152:
            self._check(
                self._cuFuncSetCacheConfig(func, _CU_FUNC_CACHE_PREFER_SHARED),
                "cuFuncSetCacheConfig",
            )
            shared_static = ctypes.c_int(0)
            self._check(
                self._cuFuncGetAttribute(ctypes.byref(shared_static), _CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, func),
                "cuFuncGetAttribute(SHARED_SIZE_BYTES)",
            )
            self._check(
                self._cuFuncSetAttribute(
                    func,
                    _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    shared_optin.value - shared_static.value,
                ),
                "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
            )
        if non_portable_cluster:
            self._check(
                self._cuFuncSetAttribute(func, _CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED, 1),
                "cuFuncSetAttribute(NON_PORTABLE_CLUSTER_SIZE_ALLOWED)",
            )
        return int(mod.value), int(func.value), int(n_regs.value), int(local_bytes.value) // 4, int(n_max_threads.value)

    def launch_ex(self, config: _CULaunchConfig, func_handle: int, param_ptrs: Any) -> None:
        self._check(
            self._cuLaunchKernelEx(ctypes.byref(config), ctypes.c_void_p(func_handle), param_ptrs, None),
            "cuLaunchKernelEx",
        )

_DRIVER_LOCK = threading.Lock()

_DEFAULT_DRIVER: DirectCudaDriver | None = None

def default_cuda_driver() -> DirectCudaDriver:
    global _DEFAULT_DRIVER
    with _DRIVER_LOCK:
        if _DEFAULT_DRIVER is None:
            _DEFAULT_DRIVER = DirectCudaDriver()
        return _DEFAULT_DRIVER
