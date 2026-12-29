# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA 12.3+ Driver API ctypes ABI definitions for ``cuGraphAddNode``."""

from __future__ import annotations

import ctypes

from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal.graph_builder import GraphCopyKind

CU_GRAPH_NODE_TYPE_KERNEL = 0
CU_GRAPH_NODE_TYPE_MEMCPY = 1
CU_GRAPH_NODE_TYPE_HOST = 3

CU_MEMORYTYPE_HOST = 1
CU_MEMORYTYPE_DEVICE = 2

_COPY_MEMORY_TYPES: dict[GraphCopyKind, tuple[int, int]] = {
    "h2d": (CU_MEMORYTYPE_HOST, CU_MEMORYTYPE_DEVICE),
    "d2h": (CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST),
    "d2d": (CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_DEVICE),
    "h2h": (CU_MEMORYTYPE_HOST, CU_MEMORYTYPE_HOST),
}

CUHostFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)


class CUDAKernelNodeParamsV3(ctypes.Structure):
    _fields_ = (
        ("func", ctypes.c_void_p),
        ("gridDimX", ctypes.c_uint32),
        ("gridDimY", ctypes.c_uint32),
        ("gridDimZ", ctypes.c_uint32),
        ("blockDimX", ctypes.c_uint32),
        ("blockDimY", ctypes.c_uint32),
        ("blockDimZ", ctypes.c_uint32),
        ("sharedMemBytes", ctypes.c_uint32),
        ("kernelParams", ctypes.POINTER(ctypes.c_void_p)),
        ("extra", ctypes.POINTER(ctypes.c_void_p)),
        ("kern", ctypes.c_void_p),
        ("ctx", ctypes.c_void_p),
    )


class CUDAMemcpy3DV2(ctypes.Structure):
    _fields_ = (
        ("srcXInBytes", ctypes.c_size_t),
        ("srcY", ctypes.c_size_t),
        ("srcZ", ctypes.c_size_t),
        ("srcLOD", ctypes.c_size_t),
        ("srcMemoryType", ctypes.c_int),
        ("srcHost", ctypes.c_void_p),
        ("srcDevice", ctypes.c_uint64),
        ("srcArray", ctypes.c_void_p),
        ("reserved0", ctypes.c_void_p),
        ("srcPitch", ctypes.c_size_t),
        ("srcHeight", ctypes.c_size_t),
        ("dstXInBytes", ctypes.c_size_t),
        ("dstY", ctypes.c_size_t),
        ("dstZ", ctypes.c_size_t),
        ("dstLOD", ctypes.c_size_t),
        ("dstMemoryType", ctypes.c_int),
        ("dstHost", ctypes.c_void_p),
        ("dstDevice", ctypes.c_uint64),
        ("dstArray", ctypes.c_void_p),
        ("reserved1", ctypes.c_void_p),
        ("dstPitch", ctypes.c_size_t),
        ("dstHeight", ctypes.c_size_t),
        ("WidthInBytes", ctypes.c_size_t),
        ("Height", ctypes.c_size_t),
        ("Depth", ctypes.c_size_t),
    )


class CUDAMemcpyNodeParams(ctypes.Structure):
    _fields_ = (
        ("flags", ctypes.c_int),
        ("reserved", ctypes.c_int),
        ("copyCtx", ctypes.c_void_p),
        ("copyParams", CUDAMemcpy3DV2),
    )


class CUDAHostNodeParamsV2(ctypes.Structure):
    _fields_ = (
        ("fn", CUHostFn),
        ("userData", ctypes.c_void_p),
    )


class _CUGraphNodeParamsUnion(ctypes.Union):
    _fields_ = (
        ("reserved1", ctypes.c_longlong * 29),
        ("kernel", CUDAKernelNodeParamsV3),
        ("memcpy", CUDAMemcpyNodeParams),
        ("host", CUDAHostNodeParamsV2),
    )


class CUGraphNodeParams(ctypes.Structure):
    _fields_ = (
        ("type", ctypes.c_int),
        ("reserved0", ctypes.c_int * 3),
        ("params", _CUGraphNodeParamsUnion),
        ("reserved2", ctypes.c_longlong),
    )


assert ctypes.sizeof(CUGraphNodeParams) == 256


def build_memcpy3d_params(
    *, dst_ptr: int, src_ptr: int, nbytes: int, copy_kind: GraphCopyKind,
) -> CUDAMemcpy3DV2:
    """Populate a linear 1-D ``CUDA_MEMCPY3D_v2`` descriptor."""
    if nbytes <= 0:
        raise RuntimeContractError(f"CUDA 1-D graph memcpy requires positive nbytes, got {nbytes}.")
    src_type, dst_type = _COPY_MEMORY_TYPES[copy_kind]
    desc = CUDAMemcpy3DV2()
    desc.srcMemoryType = src_type
    if src_type == CU_MEMORYTYPE_HOST:
        desc.srcHost = ctypes.c_void_p(src_ptr)
    else:
        desc.srcDevice = ctypes.c_uint64(src_ptr)
    desc.dstMemoryType = dst_type
    if dst_type == CU_MEMORYTYPE_HOST:
        desc.dstHost = ctypes.c_void_p(dst_ptr)
    else:
        desc.dstDevice = ctypes.c_uint64(dst_ptr)
    desc.WidthInBytes = ctypes.c_size_t(nbytes)
    desc.Height = ctypes.c_size_t(1)
    desc.Depth = ctypes.c_size_t(1)
    return desc


__all__ = [
    "CUHostFn",
    "CU_GRAPH_NODE_TYPE_HOST",
    "CU_GRAPH_NODE_TYPE_KERNEL",
    "CU_GRAPH_NODE_TYPE_MEMCPY",
    "CU_MEMORYTYPE_DEVICE",
    "CU_MEMORYTYPE_HOST",
    "CUDAHostNodeParamsV2",
    "CUDAKernelNodeParamsV3",
    "CUDAMemcpy3DV2",
    "CUDAMemcpyNodeParams",
    "CUGraphNodeParams",
    "build_memcpy3d_params",
]
