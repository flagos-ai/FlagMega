# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA CUDA Driver memory transfer, host pinning, and VMM primitives."""

from __future__ import annotations

import ctypes
from functools import lru_cache

from flagmega.errors import ArtifactError, RuntimeContractError

CUDA_ERROR_NOT_SUPPORTED = 801
_CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED = 102
_CU_MEM_ALLOCATION_TYPE_PINNED = 1
_CU_MEM_LOCATION_TYPE_DEVICE = 1
_CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3
_CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0
_CU_MEMHOSTALLOC_DEVICEMAP = 0x02
_CU_MEMHOSTREGISTER_PORTABLE = 0x01
_CU_MEMHOSTREGISTER_DEVICEMAP = 0x02
_CU_MEMHOSTREGISTER_READ_ONLY = 0x08


class ReadonlyHostRegistrationUnsupportedError(ArtifactError):
    """Raised when the driver does not support read-only host page pinning."""


class _CUmemLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location", _CUmemLocation),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class _CUmemAccessDesc(ctypes.Structure):
    _fields_ = [("location", _CUmemLocation), ("flags", ctypes.c_int)]


@lru_cache(maxsize=1)
def cuda_memory_driver() -> ctypes.CDLL | None:
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    driver.cuMemcpyDtoHAsync_v2.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
    driver.cuMemcpyHtoDAsync_v2.argtypes = (ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    driver.cuMemcpyDtoDAsync_v2.argtypes = (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p)
    driver.cuMemHostAlloc.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
    driver.cuMemFreeHost.argtypes = (ctypes.c_void_p,)
    driver.cuMemHostRegister_v2.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    driver.cuMemHostUnregister.argtypes = (ctypes.c_void_p,)
    driver.cuMemHostGetDevicePointer_v2.argtypes = (
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint,
    )
    driver.cuDeviceGet.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int)
    driver.cuDeviceGetAttribute.argtypes = (ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)
    driver.cuMemGetAllocationGranularity.argtypes = (
        ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(_CUmemAllocationProp), ctypes.c_int,
    )
    driver.cuMemAddressReserve.argtypes = (
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
    )
    driver.cuMemAddressFree.argtypes = (ctypes.c_uint64, ctypes.c_size_t)
    driver.cuMemCreate.argtypes = (
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t, ctypes.POINTER(_CUmemAllocationProp), ctypes.c_uint64,
    )
    driver.cuMemRelease.argtypes = (ctypes.c_uint64,)
    driver.cuMemMap.argtypes = (
        ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_uint64,
    )
    driver.cuMemUnmap.argtypes = (ctypes.c_uint64, ctypes.c_size_t)
    driver.cuMemSetAccess.argtypes = (
        ctypes.c_uint64, ctypes.c_size_t, ctypes.POINTER(_CUmemAccessDesc), ctypes.c_size_t,
    )
    return driver


def _require_driver() -> ctypes.CDLL:
    driver = cuda_memory_driver()
    if driver is None:
        raise RuntimeContractError("CUDA driver library libcuda.so.1 is unavailable.")
    return driver


def _check_cuda(status: int, op: str) -> None:
    if status != 0:
        raise RuntimeContractError(f"CUDA {op} failed with driver status {status}.")


def _stream_handle(stream) -> int:
    if isinstance(stream, int):
        return stream
    return int(getattr(stream, "cuda_stream", 0))


def memcpy_h2d_async(dst_device_ptr: int, src_host_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    _check_cuda(
        _require_driver().cuMemcpyHtoDAsync_v2(dst_device_ptr, src_host_ptr, nbytes, _stream_handle(stream)),
        "cuMemcpyHtoDAsync_v2",
    )


def memcpy_d2h_async(dst_host_ptr: int, src_device_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    _check_cuda(
        _require_driver().cuMemcpyDtoHAsync_v2(dst_host_ptr, src_device_ptr, nbytes, _stream_handle(stream)),
        "cuMemcpyDtoHAsync_v2",
    )


def memcpy_d2d_async(dst_device_ptr: int, src_device_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    _check_cuda(
        _require_driver().cuMemcpyDtoDAsync_v2(dst_device_ptr, src_device_ptr, nbytes, _stream_handle(stream)),
        "cuMemcpyDtoDAsync_v2",
    )


def alloc_pinned_mapped(nbytes: int) -> tuple[int, int]:
    driver = _require_driver()
    host = ctypes.c_void_p()
    status = driver.cuMemHostAlloc(ctypes.byref(host), nbytes, _CU_MEMHOSTALLOC_DEVICEMAP)
    if status:
        raise ArtifactError(f"CUDA cannot allocate pinned expert arena: driver status {status}.")
    device_ptr = ctypes.c_uint64()
    status = driver.cuMemHostGetDevicePointer_v2(ctypes.byref(device_ptr), host, 0)
    if status or not device_ptr.value:
        driver.cuMemFreeHost(host)
        raise ArtifactError(f"CUDA cannot map pinned expert arena: driver status {status}.")
    return int(host.value), int(device_ptr.value)


def free_pinned_mapped(host_ptr: int) -> None:
    if not host_ptr:
        return
    status = _require_driver().cuMemFreeHost(ctypes.c_void_p(host_ptr))
    if status:
        raise ArtifactError(f"CUDA cannot free pinned expert arena: driver status {status}.")


def register_host_readonly(host_ptr: int, nbytes: int) -> int:
    driver = _require_driver()
    flags = _CU_MEMHOSTREGISTER_PORTABLE | _CU_MEMHOSTREGISTER_DEVICEMAP | _CU_MEMHOSTREGISTER_READ_ONLY
    status = driver.cuMemHostRegister_v2(host_ptr, nbytes, flags)
    if status:
        if status == CUDA_ERROR_NOT_SUPPORTED:
            raise ReadonlyHostRegistrationUnsupportedError(
                f"GPU cannot register readonly source pages: driver status {status}."
            )
        raise ArtifactError(f"GPU cannot register readonly source pages: driver status {status}.")
    device_ptr = ctypes.c_uint64()
    status = driver.cuMemHostGetDevicePointer_v2(ctypes.byref(device_ptr), host_ptr, 0)
    if status or not device_ptr.value:
        driver.cuMemHostUnregister(host_ptr)
        raise ArtifactError(f"GPU cannot map readonly source pages: driver status {status}.")
    return int(device_ptr.value)


def unregister_host(host_ptr: int) -> None:
    if not host_ptr:
        return
    status = _require_driver().cuMemHostUnregister(host_ptr)
    if status:
        raise ArtifactError(f"GPU cannot unregister readonly source pages: driver status {status}.")


def vmm_supported(device_index: int = 0) -> bool:
    driver = cuda_memory_driver()
    if driver is None:
        return False
    dev = ctypes.c_int()
    if driver.cuDeviceGet(ctypes.byref(dev), int(device_index)) != 0:
        return False
    supported = ctypes.c_int()
    if driver.cuDeviceGetAttribute(ctypes.byref(supported), _CU_DEVICE_ATTRIBUTE_VMM_SUPPORTED, dev.value) != 0:
        return False
    return bool(supported.value)


class NvidiaVmmBackend:
    """CUDA Virtual Memory Management backend behind DeviceHal."""

    def __init__(self, device_index: int = 0) -> None:
        self._driver = _require_driver()
        self.device_index = int(device_index)
        self._prop = _CUmemAllocationProp()
        self._prop.type = _CU_MEM_ALLOCATION_TYPE_PINNED
        self._prop.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        self._prop.location.id = self.device_index
        self._access = _CUmemAccessDesc()
        self._access.location.type = _CU_MEM_LOCATION_TYPE_DEVICE
        self._access.location.id = self.device_index
        self._access.flags = _CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        gran = ctypes.c_size_t()
        _check_cuda(
            self._driver.cuMemGetAllocationGranularity(
                ctypes.byref(gran), ctypes.byref(self._prop), _CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            ),
            "cuMemGetAllocationGranularity",
        )
        self.granularity = int(gran.value)

    def reserve_va(self, nbytes: int, alignment: int | None = None) -> int:
        va = ctypes.c_uint64()
        _check_cuda(
            self._driver.cuMemAddressReserve(
                ctypes.byref(va), nbytes, alignment or self.granularity, 0, 0,
            ),
            "cuMemAddressReserve",
        )
        return int(va.value)

    def free_va(self, va: int, nbytes: int) -> None:
        _check_cuda(self._driver.cuMemAddressFree(va, nbytes), "cuMemAddressFree")

    def create_physical(self, nbytes: int) -> int:
        handle = ctypes.c_uint64()
        _check_cuda(
            self._driver.cuMemCreate(ctypes.byref(handle), nbytes, ctypes.byref(self._prop), 0),
            "cuMemCreate",
        )
        return int(handle.value)

    def release_physical(self, handle: int) -> None:
        _check_cuda(self._driver.cuMemRelease(handle), "cuMemRelease")

    def map_pages(self, va: int, nbytes: int, handle: int, offset: int = 0) -> None:
        _check_cuda(self._driver.cuMemMap(va, nbytes, offset, handle, 0), "cuMemMap")

    def unmap_pages(self, va: int, nbytes: int) -> None:
        _check_cuda(self._driver.cuMemUnmap(va, nbytes), "cuMemUnmap")

    def set_access(self, va: int, nbytes: int) -> None:
        _check_cuda(self._driver.cuMemSetAccess(va, nbytes, ctypes.byref(self._access), 1), "cuMemSetAccess")
