# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host mappings and residency policy for readonly data."""

from __future__ import annotations

import os

from flagmega.errors import ArtifactError
from flagmega.runtime.hal.host import current_host_hal
from flagmega.runtime.hal.host.linux import (
    _MADV_FLAGS,
    _MAP_ANONYMOUS,
    _MAP_FIXED,
    _MAP_PRIVATE,
    _PROT_READ,
    _PROT_WRITE,
)

MADV_WILLNEED = _MADV_FLAGS["WILLNEED"]
MADV_HUGEPAGE = _MADV_FLAGS["HUGEPAGE"]
MAP_PRIVATE = _MAP_PRIVATE
MAP_ANONYMOUS = _MAP_ANONYMOUS
MAP_FIXED = _MAP_FIXED
PROT_READ = _PROT_READ
PROT_WRITE = _PROT_WRITE


def _map_readonly_rdata(torch, path, nbytes, offset, segment_nbytes, entries=()):
    """Map one verified rdata image read-only instead of copying it into RSS.

    The digest above already streamed the file, so its pages are hot in the OS
    page cache and every process serving this artifact shares them.  The image
    must never be permuted in place: a write faults instead of corrupting it.
    """

    import warnings

    host_hal = current_host_hal()
    policy = _rdata_memory_policy_from_env()
    with open(path, "rb") as image:
        if os.fstat(image.fileno()).st_size != nbytes:
            raise ArtifactError("Readonly rdata image size does not match its index.")
        if os.environ.get("FLAGMEGA_RDATA_ANON_THP") == "1":
            mapping = _copy_rdata_to_anonymous_huge_pages(image, nbytes)
        elif any(policy.values()):
            mapping = host_hal.map_private_rw(image.fileno(), nbytes)
            _apply_rdata_memory_policy(mapping, entries, image_fd=image.fileno(), policy=policy)
        else:
            mapping = host_hal.map_readonly(image.fileno(), nbytes)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        host = torch.frombuffer(mapping, dtype=torch.uint8)
    host._readonly_mapping = mapping
    return host.narrow(0, offset, segment_nbytes)

def _copy_rdata_to_anonymous_huge_pages(image, nbytes):
    """Experimental (FLAGMEGA_RDATA_ANON_THP=1): serve rdata from 2 MiB pages.

    File mappings cannot use transparent huge pages without
    CONFIG_READ_ONLY_THP_FOR_FS, so every 4 KiB page of a multi-GiB image costs
    its own TLB walk.  This copies the already verified image into an
    anonymous MADV_HUGEPAGE mapping and drops the file's page cache so the
    image is not resident twice.  The copy is private and not shared between
    processes; the file stays the source of truth.
    """

    import sys
    import time

    host_hal = current_host_hal()
    started = time.time()
    mapping = host_hal.map_anonymous_rw(nbytes)
    host_hal.advise_mapping(mapping, "HUGEPAGE")
    view = memoryview(mapping)
    chunk = 64 << 20
    try:
        offset = 0
        while offset < nbytes:
            count = image.readinto(view[offset:min(offset + chunk, nbytes)])
            if not count:
                raise ArtifactError("Readonly rdata image ended before its indexed size.")
            host_hal.advise_file(image.fileno(), offset, count, "DONTNEED")
            offset += count
    finally:
        view.release()
    huge = None
    try:
        with open("/proc/self/smaps_rollup") as rollup:
            huge = next((line.split()[1] for line in rollup if line.startswith("AnonHugePages:")), None)
    except OSError:
        pass
    print(f"[flagmega-rdata] anonymous THP copy {nbytes / (1 << 30):.2f} GiB in {time.time() - started:.1f}s, "
          f"process AnonHugePages {huge} kB", file=sys.stderr, flush=True)
    return mapping

def _rdata_memory_policy_from_env():
    """Per-tensor rdata memory policy selected by comma-separated name substrings.

    Default empty: the image stays a plain read-only file mapping.  ``willneed``
    populates the page cache for a range, ``mlock`` pins it (needs RLIMIT_MEMLOCK
    headroom or CAP_IPC_LOCK), and ``thp`` remaps the range to anonymous 2 MiB
    pages (file mappings cannot use THP without CONFIG_READ_ONLY_THP_FOR_FS).
    """

    def split(name):
        return tuple(part.strip() for part in os.environ.get(name, "").split(",") if part.strip())

    return {
        "willneed": split("FLAGMEGA_RDATA_WILLNEED_TENSORS"),
        "mlock": split("FLAGMEGA_RDATA_MLOCK_TENSORS"),
        "thp": split("FLAGMEGA_RDATA_THP_TENSORS"),
        "exclude": split("FLAGMEGA_RDATA_EXCLUDE_TENSORS"),
    }

def _rdata_memory_actions(entries, policy):
    """Pure selection of ``(kind, buffer, offset, nbytes)`` treatments per tensor.

    A ``*`` pattern matches every tensor; ``exclude`` substrings suppress all
    treatments for a tensor (e.g. pin the whole compute set except the PLE table).
    THP supersedes WILLNEED for the same range: the range becomes anonymous and
    fully resident during the sequential copy, so a file readahead hint is moot.
    mlock is additive and may pin either a file range or the anonymous THP range.
    """

    actions = []
    exclude = policy.get("exclude", ())
    for entry in entries:
        name = str(entry.get("buffer") or entry.get("key") or "")
        if any(pattern in name for pattern in exclude):
            continue
        offset = int(entry["offset"])
        nbytes = int(entry["nbytes"])

        def matches(patterns, name=name):
            return "*" in patterns or any(pattern in name for pattern in patterns)

        if matches(policy.get("thp", ())):
            actions.append(("thp", name, offset, nbytes))
        elif matches(policy.get("willneed", ())):
            actions.append(("willneed", name, offset, nbytes))
        if matches(policy.get("mlock", ())):
            actions.append(("mlock", name, offset, nbytes))
    return actions

def _apply_rdata_memory_policy(mapping, entries, *, image_fd=None, policy=None):
    """Apply the selected per-tensor residency / huge-page policy to a mapping.

    The mapping must be a writable private mapping so its base address can be
    taken and individual ranges remapped.  Verified bytes are never permuted:
    THP copies the exact image bytes into the anonymous range before dropping
    the file's page cache for it.
    """

    import ctypes
    import sys
    import time

    policy = _rdata_memory_policy_from_env() if policy is None else policy
    actions = _rdata_memory_actions(entries, policy)
    if not actions:
        return
    host_hal = current_host_hal()
    base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    page = host_hal.page_size()
    started = time.time()
    for kind, name, offset, nbytes in actions:
        # rdata tensors are 256-byte aligned, not page aligned; madvise/mlock and
        # MAP_FIXED require whole pages.  Round the range out and copy the exact
        # file bytes for the rounded range so neighbouring partial pages survive.
        start = (offset // page) * page
        length = ((offset + nbytes + page - 1) // page) * page - start
        addr = base + start
        if kind == "willneed":
            if not host_hal.advise_memory(addr, length, "WILLNEED"):
                print(f"[flagmega-rdata] WILLNEED {name} failed errno={ctypes.get_errno()}",
                      file=sys.stderr, flush=True)
        elif kind == "thp":
            if image_fd is None:
                raise ArtifactError("Selective rdata THP requires the image file descriptor.")
            new = host_hal.remap_anonymous_fixed(addr, length)
            if new != addr:
                raise ArtifactError("Selective rdata THP MAP_FIXED remap did not land in place.")
            host_hal.advise_memory(addr, length, "HUGEPAGE")
            chunk = 64 << 20
            copied = 0
            # The image need not be page-padded; the rounded range can extend past
            # EOF.  Copy only the real bytes and leave the tail zero (unused).
            file_size = os.fstat(image_fd).st_size
            copy_len = min(length, max(0, file_size - start))
            while copied < copy_len:
                data = host_hal.pread(image_fd, min(chunk, copy_len - copied), start + copied)
                if not data:
                    raise ArtifactError("Readonly rdata image ended before its indexed size.")
                ctypes.memmove(addr + copied, data, len(data))
                copied += len(data)
            host_hal.protect_readonly(addr, length)
            host_hal.advise_file(image_fd, start, length, "DONTNEED")
        elif kind == "mlock" and not host_hal.lock_pages(addr, length):
            print(f"[flagmega-rdata] mlock {name} ({length / (1 << 30):.2f} GiB) failed "
                  f"errno={ctypes.get_errno()} (RLIMIT_MEMLOCK / CAP_IPC_LOCK)",
                  file=sys.stderr, flush=True)
    print(f"[flagmega-rdata] memory policy {[(k, n) for k, n, _, _ in actions]} "
          f"applied in {time.time() - started:.1f}s", file=sys.stderr, flush=True)

def _stream_readonly_image(torch, path, offset: int, nbytes: int, device):
    """Copy a file segment to the device through one pinned buffer.

    ROCm pins a private file mapping for the transfer, which turns every page into
    anonymous memory: a 20 GB image then needs 20 GB of host memory at once.
    """
    pool = torch.empty((nbytes,), dtype=torch.uint8, device=device)
    buffer = torch.empty((min(nbytes, 256 << 20),), dtype=torch.uint8, pin_memory=True)
    view = memoryview(buffer.numpy())
    with open(path, "rb", buffering=0) as source:
        source.seek(offset)
        position = 0
        while position < nbytes:
            count = source.readinto(view[:min(len(view), nbytes - position)])
            if not count:
                raise ArtifactError(f"Short readonly image read from {path}.")
            pool[position:position + count].copy_(buffer[:count])
            position += count
    view.release()
    return pool
