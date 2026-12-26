# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned mappings and verified image transfers for expert banks."""

from __future__ import annotations

import ctypes
import hashlib
import mmap
from itertools import pairwise
from math import prod
from pathlib import Path

from flagmega.errors import ArtifactError

SOURCE_COPY_CHUNK_BYTES = 8 * 1024 * 1024

BANK_STREAM_CHUNK_BYTES = 32 * 1024 * 1024


def _contiguous_source_copy(program, layouts, sources, destination_nbytes):
    """Prove a complete byte copy, without inspecting source payloads.

    The normal artifact validator remains responsible for source/program
    integrity. A nonempty map, transform, concat or partial owner needs the
    generic address kernel even if its total size matches a dense tensor.
    """
    shape = tuple(program["shape"])
    concat = tuple(program["concat_shape"])
    axis = program["axis"]
    if (len(layouts) != 1 or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(axis) is not int or not 0 <= axis < len(concat)
            or any(type(n) is not int or n <= 0 for n in concat)
            or prod(concat) != prod(shape)
            or program["transforms"] not in ([], ())
            or len(program["operands"]) != 1):
        return None
    destination, component_shape, maps = layouts[0]
    if (any(type(n) is not int for n in component_shape)
            or tuple(component_shape) != shape or maps not in ([], ())):
        return None
    count = prod(shape)
    operand = program["operands"][0]
    source, offset = operand["source"], operand["offset"]
    if (any(type(n) is not int for n in
            (destination, destination_nbytes, source, offset, operand["nbytes"], operand["extent"]))
            or not 0 <= source < len(sources)
            or not 0 <= destination <= destination_nbytes - count
            or operand["nbytes"] != count or operand["extent"] != concat[axis]):
        return None
    source_nbytes = sources[source]["nbytes"]
    ranges = program["ranges"]
    if (type(source_nbytes) is not int or not 0 <= offset <= source_nbytes - count
            or len(ranges) != 1 or len(ranges[0]) != 2
            or any(type(n) is not int for n in ranges[0])
            or tuple(ranges[0]) != (destination, count)):
        return None
    # With no maps or transforms, a contiguous reshape preserves the flat
    # index. One full concat operand preserves it in the source as well.
    return source, offset, destination, count

def _copy_source_bytes(pool, source, source_offset, destination, count):
    """Keep the file view alive through each bounded, synchronous H2D copy."""

    for begin in range(0, count, SOURCE_COPY_CHUNK_BYTES):
        size = min(SOURCE_COPY_CHUNK_BYTES, count - begin)
        pool.narrow(0, destination + begin, size).copy_(
            source.narrow(0, source_offset + begin, size), non_blocking=False)

def byte_addresses(program, shape, maps, start, count):
    """Resolve source operands and byte offsets for a bounded output interval."""
    import numpy as np
    local = np.arange(start, start + count, dtype=np.int64)
    flat = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=np.bool_)
    for axis, capacity in enumerate(shape):
        coord = local // prod(shape[axis + 1:]) % capacity
        if axis < len(maps):
            active, stages = maps[axis]
            valid &= coord < active
            for index, block, shards, capacity in stages:
                coord = (
                    coord + index * capacity
                    if block == 0
                    else (coord // block) * (shards * block) + index * block + coord % block
                )
        flat += coord * prod(program["shape"][axis + 1 :])
    for transform in program["transforms"]:
        shape = transform["shape"]
        flat = sum((flat // prod(shape[axis + 1:]) % capacity) * transform["source_strides"][axis]
                   for axis, capacity in enumerate(shape))
    concat = program["concat_shape"]
    axis = program["axis"]
    trailing = prod(concat[axis + 1:])
    axis_coord = flat // trailing % concat[axis]
    prefix = np.concatenate(([0], np.cumsum([operand["extent"] for operand in program["operands"]])))
    child = np.searchsorted(prefix, axis_coord, side="right") - 1
    extent = np.diff(prefix)[child]
    address = ((flat // (concat[axis] * trailing)) * extent + axis_coord - prefix[child]) * trailing + flat % trailing
    return child, address, valid

class _ReadonlyRegistrationUnsupportedError(ArtifactError):
    pass

class _RegisteredFile:
    """Read-only file pages mapped into CUDA, with explicit pin lifetime."""
    def __init__(self, path, offset=0, nbytes=None):
        import numpy as np

        from flagmega.runtime.memory.source_rdata import CUDA_ERROR_NOT_SUPPORTED
        size = Path(path).stat().st_size
        if nbytes is None:
            nbytes = size - offset
        if offset < 0 or offset % mmap.PAGESIZE or nbytes <= 0 or offset + nbytes > size:
            raise ArtifactError("Readonly source registration needs an aligned, nonempty file range.")
        self.offset = offset
        import torch
        # ROCm's torch reports device type "cuda" but ships no libcuda; the HIP
        # host-register API mirrors the CUDA one, so route by build. Mapped
        # (0x02) is required before a device pointer can be taken on either.
        if getattr(torch.version, "hip", None):
            self.driver = ctypes.CDLL("libamdhip64.so")
            register = self.driver.hipHostRegister
            get_pointer = self.driver.hipHostGetDevicePointer
            self._unregister = self.driver.hipHostUnregister
            register_flags = 0x01 | 0x02
        else:
            self.driver = ctypes.CDLL("libcuda.so.1")
            register = self.driver.cuMemHostRegister_v2
            get_pointer = self.driver.cuMemHostGetDevicePointer_v2
            self._unregister = self.driver.cuMemHostUnregister
            register_flags = 0x01 | 0x02 | 0x08
        register.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
        get_pointer.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        self._unregister.argtypes = (ctypes.c_void_p,)
        self.array = np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=(nbytes,))
        self.nbytes = self.array.nbytes
        self.registered = False
        self.address = int(self.array.ctypes.data)
        result = register(self.address, self.array.nbytes, register_flags)
        if result:
            self.array._mmap.close()
            error = (_ReadonlyRegistrationUnsupportedError
                     if result == CUDA_ERROR_NOT_SUPPORTED and register_flags & 0x08 else ArtifactError)
            raise error(f"GPU cannot register readonly source pages: driver status {result}.")
        self.registered = True
        pointer = ctypes.c_uint64()
        result = get_pointer(ctypes.byref(pointer), self.address, 0)
        if result or not pointer.value:
            self.close()
            raise ArtifactError(f"GPU cannot map readonly source pages: driver status {result}.")
        self.device_pointer = pointer.value

    def close(self):
        if not self.registered:
            return
        result = self._unregister(self.address)
        self.registered = False
        self.array._mmap.close()
        if result:
            raise ArtifactError(f"GPU cannot unregister readonly source pages: driver status {result}.")

class _MappedBankPointer:
    """Triton pointer protocol for registered host memory's device alias."""

    def __init__(self, owner, dtype):
        self._owner = owner
        self.dtype = dtype

    @property
    def nbytes(self):
        return self._owner.nbytes

    @property
    def host_address(self):
        if not self._owner.registered:
            raise ArtifactError("Expert bank mapped pointer has been retired.")
        return self._owner.address

    def data_ptr(self):
        if not self._owner.registered:
            raise ArtifactError("Expert bank mapped pointer has been retired.")
        return self._owner.device_pointer

def _copy_verified_image(path, nbytes, digest, write, *, verify_hash=True):

    checksum = hashlib.sha256() if verify_hash else None
    offset = 0
    chunk = bytearray(min(SOURCE_COPY_CHUNK_BYTES, nbytes)) if nbytes else bytearray()
    with path.open("rb") as source:
        while chunk and (count := source.readinto(chunk)):
            if count > nbytes - offset:
                raise ArtifactError("C3_ASSET_HASH: expert bank image exceeds its verified extent.")
            data = memoryview(chunk)[:count]
            if checksum is not None:
                checksum.update(data)
            write(offset, data)
            offset += count
        if offset != nbytes or source.read(1) or (checksum is not None and checksum.hexdigest() != digest):
            raise ArtifactError("C3_ASSET_HASH: expert bank image size or hash differs from its manifest.")

def _stream_into_memoryview(path, nbytes, digest, target_mv, *, verify_hash=True):
    from flagmega.runtime.memory.source_rdata import BANK_STREAM_CHUNK_BYTES

    checksum = hashlib.sha256() if verify_hash else None
    offset = 0
    with path.open("rb") as source:
        while offset < nbytes:
            end = min(offset + BANK_STREAM_CHUNK_BYTES, nbytes)
            count = source.readinto(target_mv[offset:end])
            if not count:
                break
            if checksum is not None:
                checksum.update(target_mv[offset:offset + count])
            offset += count
        if offset != nbytes or source.read(1) or (checksum is not None and checksum.hexdigest() != digest):
            raise ArtifactError("C3_ASSET_HASH: expert bank image size or hash differs from its manifest.")

class _PinnedBankArena:
    """Private CUDA-mapped allocation, published once after a verified fill."""

    def __init__(self, path, nbytes, digest, *, shadow_nbytes=0, verify_hash=True):
        driver = ctypes.CDLL("libcuda.so.1")
        allocate = driver.cuMemHostAlloc
        allocate.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        get_pointer = driver.cuMemHostGetDevicePointer_v2
        get_pointer.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        self._free = driver.cuMemFreeHost
        self._free.argtypes = (ctypes.c_void_p,)
        host = ctypes.c_void_p()
        # CU_MEMHOSTALLOC_DEVICEMAP. The context retains the allocation until
        # all graph and eager readers have retired.
        result = allocate(ctypes.byref(host), nbytes + shadow_nbytes, 0x02)
        if result:
            raise ArtifactError(f"CUDA cannot allocate the pinned expert arena: driver status {result}.")
        self._host = host
        self.nbytes = nbytes + shadow_nbytes
        self.address = host.value
        self.registered = True

        try:
            if nbytes:
                target_mv = memoryview((ctypes.c_char * nbytes).from_address(self._host.value)).cast("B")
                _stream_into_memoryview(path, nbytes, digest, target_mv, verify_hash=verify_hash)
            else:
                _copy_verified_image(path, 0, digest, self.write, verify_hash=verify_hash)
            pointer = ctypes.c_uint64()
            result = get_pointer(ctypes.byref(pointer), host, 0)
            if result or not pointer.value:
                raise ArtifactError(f"CUDA cannot map the pinned expert arena: driver status {result}.")
            self.device_pointer = pointer.value
        except BaseException:
            self.close()
            raise

    def write(self, offset, data):
        ctypes.memmove(self._host.value + offset, ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data))

    def view(self, offset, count):
        return (ctypes.c_ubyte * count).from_address(self._host.value + offset)

    def close(self):
        if not self.registered:
            return
        result = self._free(self._host)
        if result:
            raise ArtifactError(f"CUDA cannot free the pinned expert arena: driver status {result}.")
        self.registered = False

def _verify_bank_addresses(bank, values):
    from flagmega.ir.bufferization.memory_pool import I64_MAX

    spans = []
    for name, root in bank.roots.items():
        val = values[name]
        begin = val.data_ptr()
        nbytes = (
            val.numel() * val.element_size()
            if name == "resident_base" and hasattr(val, "numel") else root.nbytes
        )
        if not 0 < begin <= I64_MAX - nbytes or begin % root.alignment:
            raise ArtifactError(f"Expert bank root {name!r} has an unaligned or wrapping device address.")
        spans.append((begin, begin + nbytes, name))
    spans.sort()
    for (_, end, left), (begin, _, right) in pairwise(spans):
        if begin < end:
            raise ArtifactError(f"Relocated expert bank roots {left!r} and {right!r} overlap.")
