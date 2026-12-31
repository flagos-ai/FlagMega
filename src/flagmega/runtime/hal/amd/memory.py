# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""AMD ROCm/HIP memory transfer, host pinning, and VMM primitives."""

from __future__ import annotations

import ctypes
from functools import lru_cache

from flagmega.errors import ArtifactError, RuntimeContractError

_HIP_MEMCPY_H2D = 1
_HIP_MEMCPY_D2H = 2
_HIP_MEMCPY_D2D = 3
_HIP_HOST_REGISTER_PORTABLE = 0x01
_HIP_HOST_REGISTER_MAPPED = 0x02
_HIP_HOST_MALLOC_MAPPED = 0x02


class _HipLocation(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _HipAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("handle_type", ctypes.c_int),
        ("location", _HipLocation),
        ("win32_handle", ctypes.c_void_p),
        ("compression", ctypes.c_ubyte),
        ("gpu_direct_rdma", ctypes.c_ubyte),
        ("usage", ctypes.c_ushort),
        ("reserved", ctypes.c_ubyte * 4),
    ]


class _HipAccessDesc(ctypes.Structure):
    _fields_ = [("location", _HipLocation), ("flags", ctypes.c_int)]


@lru_cache(maxsize=1)
def hip_memory_driver() -> ctypes.CDLL | None:
    try:
        hip = ctypes.CDLL("libamdhip64.so")
    except OSError:
        return None
    if hasattr(hip, "hipGetErrorString"):
        hip.hipGetErrorString.restype = ctypes.c_char_p
    specs = {
        "hipMemcpyAsync": (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p),
        "hipHostRegister": (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint),
        "hipHostUnregister": (ctypes.c_void_p,),
        "hipHostGetDevicePointer": (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint),
        "hipHostMalloc": (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint),
        "hipHostFree": (ctypes.c_void_p,),
    }
    for name, argtypes in specs.items():
        if hasattr(hip, name):
            getattr(hip, name).argtypes = argtypes
    return hip


def _require_hip() -> ctypes.CDLL:
    hip = hip_memory_driver()
    if hip is None:
        raise RuntimeContractError("ROCm HIP library libamdhip64.so is unavailable.")
    return hip


def _check_hip(hip: ctypes.CDLL, status: int, op: str) -> None:
    if status != 0:
        msg = hip.hipGetErrorString(status)
        detail = msg.decode() if isinstance(msg, (bytes, bytearray)) else str(status)
        raise RuntimeContractError(f"HIP {op} failed: {detail}.")


def _stream_handle(stream) -> int:
    if isinstance(stream, int):
        return stream
    return int(getattr(stream, "cuda_stream", 0))


def memcpy_h2d_async(dst_device_ptr: int, src_host_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    hip = _require_hip()
    _check_hip(
        hip,
        hip.hipMemcpyAsync(dst_device_ptr, src_host_ptr, nbytes, _HIP_MEMCPY_H2D, _stream_handle(stream)),
        "hipMemcpyAsync(H2D)",
    )


def memcpy_d2h_async(dst_host_ptr: int, src_device_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    hip = _require_hip()
    _check_hip(
        hip,
        hip.hipMemcpyAsync(dst_host_ptr, src_device_ptr, nbytes, _HIP_MEMCPY_D2H, _stream_handle(stream)),
        "hipMemcpyAsync(D2H)",
    )


def memcpy_d2d_async(dst_device_ptr: int, src_device_ptr: int, nbytes: int, stream) -> None:
    if nbytes <= 0:
        return
    hip = _require_hip()
    _check_hip(
        hip,
        hip.hipMemcpyAsync(dst_device_ptr, src_device_ptr, nbytes, _HIP_MEMCPY_D2D, _stream_handle(stream)),
        "hipMemcpyAsync(D2D)",
    )


def alloc_pinned_mapped(nbytes: int) -> tuple[int, int]:
    hip = _require_hip()
    host = ctypes.c_void_p()
    status = hip.hipHostMalloc(ctypes.byref(host), nbytes, _HIP_HOST_MALLOC_MAPPED)
    if status:
        raise ArtifactError(f"HIP cannot allocate pinned host arena: status {status}.")
    device_ptr = ctypes.c_uint64()
    status = hip.hipHostGetDevicePointer(ctypes.byref(device_ptr), host, 0)
    if status or not device_ptr.value:
        hip.hipHostFree(host)
        raise ArtifactError(f"HIP cannot map pinned host arena: status {status}.")
    return int(host.value), int(device_ptr.value)


def free_pinned_mapped(host_ptr: int) -> None:
    if not host_ptr:
        return
    hip = _require_hip()
    status = hip.hipHostFree(ctypes.c_void_p(host_ptr))
    if status:
        raise ArtifactError(f"HIP cannot free pinned host arena: status {status}.")


def register_host_readonly(host_ptr: int, nbytes: int) -> int:
    hip = _require_hip()
    status = hip.hipHostRegister(host_ptr, nbytes, _HIP_HOST_REGISTER_PORTABLE | _HIP_HOST_REGISTER_MAPPED)
    if status:
        raise ArtifactError(f"HIP cannot register readonly source pages: status {status}.")
    device_ptr = ctypes.c_uint64()
    status = hip.hipHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)
    if status or not device_ptr.value:
        hip.hipHostUnregister(host_ptr)
        raise ArtifactError(f"HIP cannot map readonly source pages: status {status}.")
    return int(device_ptr.value)


def unregister_host(host_ptr: int) -> None:
    if not host_ptr:
        return
    hip = _require_hip()
    status = hip.hipHostUnregister(host_ptr)
    if status:
        raise ArtifactError(f"HIP cannot unregister readonly source pages: status {status}.")


def vmm_supported(device_index: int = 0) -> bool:
    hip = hip_memory_driver()
    return hip is not None and hasattr(hip, "hipMemAddressReserve") and hasattr(hip, "hipMemCreate")


class AmdVmmBackend:
    """HIP Virtual Memory Management backend behind DeviceHal."""

    def __init__(self, device_index: int = 0) -> None:
        self._hip = _require_hip()
        self.device_index = int(device_index)
        self._prop = _HipAllocationProp(type=1, location=_HipLocation(1, self.device_index))
        self._access = _HipAccessDesc(_HipLocation(1, self.device_index), 3)
        gran = ctypes.c_size_t()
        self._call("hipMemGetAllocationGranularity", ctypes.byref(gran), ctypes.byref(self._prop), 1)
        self.granularity = max(int(gran.value), 2 << 20)

    def _call(self, name: str, *args) -> None:
        status = getattr(self._hip, name)(*args)
        if status:
            msg = self._hip.hipGetErrorString(status)
            detail = msg.decode() if isinstance(msg, (bytes, bytearray)) else str(status)
            raise ArtifactError(f"{name} failed: {detail}.")

    def reserve_va(self, nbytes: int, alignment: int | None = None) -> int:
        va = ctypes.c_void_p()
        self._call(
            "hipMemAddressReserve", ctypes.byref(va), ctypes.c_size_t(nbytes),
            ctypes.c_size_t(alignment or self.granularity), ctypes.c_void_p(0), ctypes.c_ulonglong(0),
        )
        return int(va.value)

    def free_va(self, va: int, nbytes: int) -> None:
        self._call("hipMemAddressFree", ctypes.c_void_p(va), ctypes.c_size_t(nbytes))

    def create_physical(self, nbytes: int) -> ctypes.c_void_p:
        handle = ctypes.c_void_p()
        self._call(
            "hipMemCreate", ctypes.byref(handle), ctypes.c_size_t(nbytes),
            ctypes.byref(self._prop), ctypes.c_ulonglong(0),
        )
        return handle

    def release_physical(self, handle) -> None:
        self._call("hipMemRelease", handle)

    def map_pages(self, va: int, nbytes: int, handle, offset: int = 0) -> None:
        self._call(
            "hipMemMap", ctypes.c_void_p(va), ctypes.c_size_t(nbytes),
            ctypes.c_size_t(offset), handle, ctypes.c_ulonglong(0),
        )

    def unmap_pages(self, va: int, nbytes: int) -> None:
        self._call("hipMemUnmap", ctypes.c_void_p(va), ctypes.c_size_t(nbytes))

    def set_access(self, va: int, nbytes: int) -> None:
        self._call(
            "hipMemSetAccess", ctypes.c_void_p(va), ctypes.c_size_t(nbytes),
            ctypes.byref(self._access), ctypes.c_size_t(1),
        )
