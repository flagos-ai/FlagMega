# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host OS memory, page-cache, and direct file IO hardware abstraction."""

from __future__ import annotations

import mmap
import os
from contextlib import suppress
from typing import Protocol, runtime_checkable


@runtime_checkable
class HostHal(Protocol):
    """OS-level virtual memory, page-cache, and file IO primitives."""

    os_name: str

    def page_size(self) -> int: ...
    def map_readonly(self, fd: int, nbytes: int = 0) -> mmap.mmap: ...
    def map_private_rw(self, fd: int, nbytes: int) -> mmap.mmap: ...
    def map_anonymous_rw(self, nbytes: int) -> mmap.mmap: ...
    def remap_anonymous_fixed(self, addr: int, nbytes: int) -> int: ...
    def protect_readonly(self, addr: int, nbytes: int) -> bool: ...
    def alloc_aligned_huge_pages(self, nbytes: int, alignment: int = 2 << 20) -> int: ...
    def unmap_raw(self, addr: int, nbytes: int) -> None: ...
    def advise_memory(self, addr: int, nbytes: int, advice: str) -> bool: ...
    def advise_mapping(
        self, mapping: mmap.mmap, advice: str, offset: int = 0, nbytes: int | None = None,
    ) -> bool: ...
    def lock_pages(self, addr: int, nbytes: int) -> bool: ...
    def advise_file(self, fd: int, offset: int, nbytes: int, advice: str) -> bool: ...
    def pread(self, fd: int, nbytes: int, offset: int) -> bytes: ...
    def pread_into(self, fd: int, addr: int, nbytes: int, offset: int) -> int: ...


class BaseHostHal:
    """Portable Python/POSIX fallback implementation of :class:`HostHal`."""

    os_name = "generic"

    def page_size(self) -> int:
        if hasattr(os, "sysconf"):
            with suppress(ValueError, OSError):
                return int(os.sysconf("SC_PAGE_SIZE"))
        return mmap.PAGESIZE

    def map_readonly(self, fd: int, nbytes: int = 0) -> mmap.mmap:
        return mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)

    def map_private_rw(self, fd: int, nbytes: int) -> mmap.mmap:
        return mmap.mmap(fd, nbytes, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ | mmap.PROT_WRITE)

    def map_anonymous_rw(self, nbytes: int) -> mmap.mmap:
        return mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                         prot=mmap.PROT_READ | mmap.PROT_WRITE)

    def remap_anonymous_fixed(self, addr: int, nbytes: int) -> int:
        raise OSError("remap_anonymous_fixed is not supported on this HostHal.")

    def protect_readonly(self, addr: int, nbytes: int) -> bool:
        return False

    def alloc_aligned_huge_pages(self, nbytes: int, alignment: int = 2 << 20) -> int:
        return 0

    def unmap_raw(self, addr: int, nbytes: int) -> None:
        return None

    def advise_memory(self, addr: int, nbytes: int, advice: str) -> bool:
        return False

    def advise_mapping(
        self, mapping: mmap.mmap, advice: str, offset: int = 0, nbytes: int | None = None,
    ) -> bool:
        if not hasattr(mapping, "madvise"):
            return False
        flag = getattr(mmap, f"MADV_{advice.upper()}", None)
        if flag is None:
            return False
        with suppress(OSError, ValueError):
            if nbytes is None and offset == 0:
                mapping.madvise(flag)
            elif nbytes is None:
                mapping.madvise(flag, offset)
            else:
                mapping.madvise(flag, offset, nbytes)
            return True
        return False

    def lock_pages(self, addr: int, nbytes: int) -> bool:
        return False

    def advise_file(self, fd: int, offset: int, nbytes: int, advice: str) -> bool:
        if not hasattr(os, "posix_fadvise"):
            return False
        flag = getattr(os, f"POSIX_FADV_{advice.upper()}", None)
        if flag is None:
            return False
        with suppress(OSError):
            os.posix_fadvise(fd, offset, nbytes, flag)
            return True
        return False

    def pread(self, fd: int, nbytes: int, offset: int) -> bytes:
        return os.pread(fd, nbytes, offset)

    def pread_into(self, fd: int, addr: int, nbytes: int, offset: int) -> int:
        import ctypes

        data = os.pread(fd, nbytes, offset)
        if data:
            ctypes.memmove(addr, data, len(data))
        return len(data)
