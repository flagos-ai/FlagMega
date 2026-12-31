# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned mappings and verified image transfers for expert banks."""

from __future__ import annotations

import ctypes
import hashlib
import mmap
from itertools import pairwise
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.runtime.hal import active_device_hal
from flagmega.runtime.hal.nvidia.memory import ReadonlyHostRegistrationUnsupportedError

_ReadonlyRegistrationUnsupportedError = ReadonlyHostRegistrationUnsupportedError

SOURCE_COPY_CHUNK_BYTES = 8 * 1024 * 1024

BANK_STREAM_CHUNK_BYTES = 32 * 1024 * 1024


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
