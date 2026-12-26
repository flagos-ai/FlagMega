# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Map physical host table pages and coalesce row reads."""

import ctypes
import mmap
import os
from bisect import bisect_right
from contextlib import suppress
from threading import Lock

import numpy as np

from flagmega.errors import RuntimeContractError
from flagmega.ir.formats.host_fp8 import (
    dequantize_row,
)
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.runtime.entries.tensor_abi import (
    _torch,
)
from flagmega.runtime.extensions.ngram_hash import ngram_rows


class _HostRowFile:
    def __init__(self, path):
        self.path = path
        self.fd = None
        self._lock = Lock()

    def _open_fd(self):
        fd = self.fd
        if fd is not None:
            return fd
        with self._lock:
            if self.fd is None:
                self.fd = os.open(self.path, os.O_RDONLY)
            return self.fd

    def advise_willneed(self, offset, nbytes):
        if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_WILLNEED") or nbytes <= 0:
            return
        page_size = mmap.PAGESIZE
        page_start = (offset // page_size) * page_size
        page_len = ((offset + nbytes + page_size - 1) // page_size) * page_size - page_start
        if page_len > 0:
            with suppress(OSError):
                os.posix_fadvise(self._open_fd(), page_start, page_len, os.POSIX_FADV_WILLNEED)

    def read(self, offset, nbytes):
        try:
            data = os.pread(self._open_fd(), nbytes, offset)
        except OSError as error:
            raise RuntimeContractError(f"Cannot read host staging row from {self.path}: {error}.") from error
        if len(data) != nbytes:
            raise RuntimeContractError(f"Short host staging row read from {self.path}.")
        return data

    def close(self):
        with self._lock:
            if self.fd is not None:
                os.close(self.fd)
                self.fd = None


def _populate_lookup_mapping(mapping):
    import numpy as np

    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_WILLNEED"):
        with suppress(OSError, ValueError):
            mapping.madvise(mmap.MADV_WILLNEED)
    pages = np.frombuffer(mapping, dtype=np.uint8)
    lock = getattr(ctypes.CDLL(None), "mlock", None)
    if lock is not None:
        lock.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
        if lock(pages.ctypes.data, pages.nbytes) == 0:
            return
    # The OS may deny the lock when the mapping exceeds the process limit.
    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_POPULATE_READ"):
        try:
            mapping.madvise(mmap.MADV_POPULATE_READ)
            return
        except (OSError, ValueError):
            pass
    # Older kernels may accept WILLNEED but populate only part of the file.
    pages[::mmap.PAGESIZE].sum()


class HostTablePages:
    """Map physical host table pages and coalesce row reads."""

    def _map_source(self, path):
        with open(path, "rb") as source:
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        if self._ram_lookup:
            _populate_lookup_mapping(mapping)
        elif hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM") and len(mapping) >= 1 << 20:
            # A decode step touches hash-selected rows far apart in the file.
            with suppress(OSError):
                mapping.madvise(mmap.MADV_RANDOM)
        view = memoryview(mapping)
        self._files[path] = mapping, view
        return mapping, view

    def _read_ahead(self, rows):
        """Start the disk reads of all rows together; touching them in turn would wait for each one."""
        if not hasattr(mmap.mmap, "madvise") or not hasattr(mmap, "MADV_WILLNEED"):
            return
        advised = self.__dict__.setdefault("_advised_pages", set())
        for row in rows:
            shard, local_row = self._row_location(row)
            mapped = self._files.get(self._sources[shard["source"]])
            if mapped is not None:
                start = shard["offset"] + local_row * self._row_bytes
                page = start - start % mmap.PAGESIZE
                key = (shard["source"], page, start + self._row_bytes - page)
                if key in advised:
                    continue
                advised.add(key)
                mapped[0].madvise(mmap.MADV_WILLNEED, page, start + self._row_bytes - page)

    def _row_location(self, row):
        index = bisect_right(self._shard_ends, row)
        shard = self._shards[index]
        local_row = row - (self._shard_ends[index - 1] if index else 0)
        return shard, local_row

    def _prefetch_shard_rows(self, shard, local_rows, *, sorted_rows=False):
        if len(local_rows) < 2 or not hasattr(mmap, "MADV_WILLNEED"):
            return
        mapped = self._files.get(self._sources[shard["source"]])
        if mapped is None:
            return
        mapping, _ = mapped
        limit = len(mapping)
        if not hasattr(mapping, "madvise") or limit < (1 << 20):
            return
        page_size = mmap.PAGESIZE
        rows = local_rows if sorted_rows else np.sort(local_rows)
        offsets = shard["offset"] + rows * self._row_bytes
        starts = offsets // page_size * page_size
        ends = np.minimum((offsets + self._row_bytes + page_size - 1) // page_size * page_size, limit)
        # Equal-size rows make both page endpoints monotonic after sorting.
        gaps = np.flatnonzero(starts[1:] > ends[:-1])
        range_starts = starts[np.concatenate(([0], gaps + 1))]
        range_ends = ends[np.concatenate((gaps, [len(ends) - 1]))]
        for page_start, page_end in zip(range_starts.tolist(), range_ends.tolist(), strict=True):
            with suppress(OSError, ValueError):
                mapping.madvise(mmap.MADV_WILLNEED, page_start, page_end - page_start)

    def _prefetch_locations(self, locations):
        if self._ram_lookup:
            return
        page_size = mmap.PAGESIZE
        row_bytes = self._row_bytes
        has_madvise = hasattr(mmap, "MADV_WILLNEED")
        for shard, local in locations:
            path = self._sources[shard["source"]]
            offset = shard["offset"] + local * row_bytes
            row_file = self._row_files.get(path)
            if row_file is not None:
                row_file.advise_willneed(offset, row_bytes)
                continue
            if not has_madvise:
                continue
            mapped = self._files.get(path)
            if mapped is None:
                continue
            mapping, _ = mapped
            limit = len(mapping)
            if not hasattr(mapping, "madvise") or limit < (1 << 20):
                continue
            page_start = (offset // page_size) * page_size
            page_end = min(limit, ((offset + row_bytes + page_size - 1) // page_size) * page_size)
            if page_end > page_start:
                with suppress(OSError, ValueError):
                    mapping.madvise(mmap.MADV_WILLNEED, page_start, page_end - page_start)

    def resolve_rows(self, token, context):
        """Resolve n-gram row indices once and check cache without blocking on syscalls."""
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        if not self._q8_0 and self._native_encoding is None:
            return rows, True
        cached = self._cache
        return rows, all(row in cached for row in rows)

    def is_cached(self, token, context):
        if not self._q8_0 and self._native_encoding is None:
            return True
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        cached = self._cache
        return all(row in cached for row in rows)

    def _read_row(self, row):
        shard, local_row = self._row_location(row)
        with self._read(shard, local_row * self._row_bytes, self._row_bytes) as payload:
            if self._native_encoding is not None:
                torch = _torch()
                packed = torch.frombuffer(bytearray(payload), dtype=torch.uint8).reshape(1, -1)
                return decode_native_rows(packed, self._native_encoding).numpy().tobytes()
            scale = shard.get("weight_scale")
            if scale is None:
                return bytes(payload)
            with self._read(scale, local_row * 4 if scale["per_row"] else 0, 4) as weight_scale:
                return dequantize_row(payload, weight_scale, self._descriptor["host_dtype"])

    def _read(self, span, relative, nbytes):
        path = self._sources[span["source"]]
        if path in self._row_files:
            return memoryview(self._row_files[path].read(span["offset"] + relative, nbytes))
        try:
            mapped = self._files.get(path)
            if mapped is None:
                mapped = self._map_source(path)
            _, source = mapped
        except (OSError, ValueError) as error:
            raise RuntimeContractError(f"Cannot read host staging row from {path}: {error}.") from error
        start = span["offset"] + relative
        if start + nbytes > len(source):
            raise RuntimeContractError(f"Short host staging row read from {path}.")
        return source[start:start + nbytes]
