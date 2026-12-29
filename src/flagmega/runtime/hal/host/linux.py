# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Linux HostHal implementation backed by libc virtual memory & page-cache syscalls."""

from __future__ import annotations

import ctypes
from functools import lru_cache

from flagmega.runtime.hal.host.base import BaseHostHal

_PROT_READ = 0x1
_PROT_WRITE = 0x2
_MAP_PRIVATE = 0x02
_MAP_FIXED = 0x10
_MAP_ANONYMOUS = 0x20
_MAP_FAILED = ctypes.c_void_p(-1).value

_MADV_FLAGS = {
    "RANDOM": 1,
    "WILLNEED": 3,
    "DONTNEED": 4,
    "HUGEPAGE": 14,
    "POPULATE_READ": 22,
    "COLLAPSE": 25,
}


@lru_cache(maxsize=1)
def _linux_libc() -> ctypes.CDLL | None:
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
    except OSError:
        return None
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_long,
    ]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.madvise.restype = ctypes.c_int
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mlock.restype = ctypes.c_int
    libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.mprotect.restype = ctypes.c_int
    libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
    libc.pread.restype = ctypes.c_ssize_t
    return libc


class LinuxHostHal(BaseHostHal):
    """Linux OS implementation of :class:`HostHal`."""

    os_name = "linux"

    def remap_anonymous_fixed(self, addr: int, nbytes: int) -> int:
        libc = _linux_libc()
        if libc is None:
            raise OSError("Linux libc.so.6 is unavailable for MAP_FIXED remap.")
        new = libc.mmap(
            ctypes.c_void_p(addr), ctypes.c_size_t(nbytes),
            _PROT_READ | _PROT_WRITE, _MAP_PRIVATE | _MAP_ANONYMOUS | _MAP_FIXED, -1, 0,
        )
        return int(new or 0)

    def protect_readonly(self, addr: int, nbytes: int) -> bool:
        libc = _linux_libc()
        if libc is None:
            return False
        return libc.mprotect(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), _PROT_READ) == 0

    def alloc_aligned_huge_pages(self, nbytes: int, alignment: int = 2 << 20) -> int:
        libc = _linux_libc()
        if libc is None or nbytes <= 0:
            return 0
        extra = nbytes + alignment
        raw = libc.mmap(
            None, ctypes.c_size_t(extra), _PROT_READ | _PROT_WRITE,
            _MAP_PRIVATE | _MAP_ANONYMOUS, -1, 0,
        )
        if raw in (None, 0, _MAP_FAILED):
            return 0
        raw_addr = int(raw)
        aligned = (raw_addr + alignment - 1) & ~(alignment - 1)
        head = aligned - raw_addr
        tail = (raw_addr + extra) - (aligned + nbytes)
        if head > 0:
            libc.munmap(ctypes.c_void_p(raw_addr), ctypes.c_size_t(head))
        if tail > 0:
            libc.munmap(ctypes.c_void_p(aligned + nbytes), ctypes.c_size_t(tail))
        libc.madvise(ctypes.c_void_p(aligned), ctypes.c_size_t(nbytes), _MADV_FLAGS["HUGEPAGE"])
        return aligned

    def unmap_raw(self, addr: int, nbytes: int) -> None:
        libc = _linux_libc()
        if libc is not None and addr and nbytes:
            libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes))

    def advise_memory(self, addr: int, nbytes: int, advice: str) -> bool:
        libc = _linux_libc()
        flag = _MADV_FLAGS.get(advice.upper())
        if libc is None or flag is None or nbytes <= 0:
            return False
        return libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), flag) == 0

    def lock_pages(self, addr: int, nbytes: int) -> bool:
        libc = _linux_libc()
        if libc is None or nbytes <= 0:
            return False
        return libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes)) == 0

    def pread_into(self, fd: int, addr: int, nbytes: int, offset: int) -> int:
        libc = _linux_libc()
        if libc is None:
            return super().pread_into(fd, addr, nbytes, offset)
        return int(libc.pread(int(fd), ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), ctypes.c_longlong(offset)))
