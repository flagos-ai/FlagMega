# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host row file I/O, mmap residency, and packed verify gather helpers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from flagmega.runtime.memory.host_tables.host_table_pages import _HostRowFile as _HostRowFile
from flagmega.runtime.memory.host_tables.host_table_pages import _populate_lookup_mapping as _populate_lookup_mapping


class _PackedRowGather:
    def __init__(self):
        self._pool = None

    def copy(self, source, indices, destination, selected=slice(None)):
        import numpy as np

        def copy_range(begin, end):
            if isinstance(selected, slice):
                np.take(source, indices[begin:end], axis=0, out=destination[begin:end], mode="clip")
            else:
                destination[selected[begin:end]] = source[indices[begin:end]]

        count = len(indices)
        workers = min(8, max(1, count // 256))
        if workers == 1:
            copy_range(0, count)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="packed-lookup")
        step = -(-count // workers)
        futures = [self._pool.submit(copy_range, start, min(start + step, count)) for start in range(0, count, step)]
        try:
            for future in futures:
                future.result()
        finally:
            # Join every shard reader before its mmap view is released.
            from concurrent.futures import wait

            wait(futures)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None


@dataclass(frozen=True)
class _PackedVerifyRows:
    layout: tuple
    hosts: tuple
    upload: Any
    packed: Any
    decoded: Any
    ids: Any
    rows: tuple
    decode_bindings: tuple
    unpack: Any
