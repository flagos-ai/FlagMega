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
from flagmega.runtime.hal import active_device_hal
from flagmega.runtime.hal.nvidia.memory import ReadonlyHostRegistrationUnsupportedError

_ReadonlyRegistrationUnsupportedError = ReadonlyHostRegistrationUnsupportedError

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

class _RegisteredFile:
    """Read-only file pages pinned via DeviceHal, with explicit lifetime."""
    def __init__(self, path, offset=0, nbytes=None, *, hal=None):
        import numpy as np

        size = Path(path).stat().st_size
        if nbytes is None:
            nbytes = size - offset
        if offset < 0 or offset % mmap.PAGESIZE or nbytes <= 0 or offset + nbytes > size:
            raise ArtifactError("Readonly source registration needs an aligned, nonempty file range.")
        self.offset = offset
        self._hal = active_device_hal() if hal is None else hal
        self.array = np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=(nbytes,))
        self.nbytes = self.array.nbytes
        self.registered = False
        self.address = int(self.array.ctypes.data)
        try:
            self.device_pointer = self._hal.register_host_readonly(self.address, self.array.nbytes)
        except BaseException:
            self.array._mmap.close()
            raise
        self.registered = True

    def close(self):
        if not self.registered:
            return
        self.registered = False
        try:
            self._hal.unregister_host(self.address)
        finally:
            self.array._mmap.close()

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
    """Private DeviceHal-mapped pinned host allocation, published once after a verified fill."""

    def __init__(self, path, nbytes, digest, *, shadow_nbytes=0, verify_hash=True, hal=None):
        self._hal = active_device_hal() if hal is None else hal
        host_ptr, device_ptr = self._hal.alloc_pinned_mapped(nbytes + shadow_nbytes)
        self._host = ctypes.c_void_p(host_ptr)
        self.nbytes = nbytes + shadow_nbytes
        self.address = host_ptr
        self.device_pointer = device_ptr
        self.registered = True

        try:
            if nbytes:
                target_mv = memoryview((ctypes.c_char * nbytes).from_address(self.address)).cast("B")
                _stream_into_memoryview(path, nbytes, digest, target_mv, verify_hash=verify_hash)
            else:
                _copy_verified_image(path, 0, digest, self.write, verify_hash=verify_hash)
        except BaseException:
            self.close()
            raise

    def write(self, offset, data):
        ctypes.memmove(self.address + offset, ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data))

    def view(self, offset, count):
        return (ctypes.c_ubyte * count).from_address(self.address + offset)

    def close(self):
        if not self.registered:
            return
        self.registered = False
        self._hal.free_pinned_mapped(self.address)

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
