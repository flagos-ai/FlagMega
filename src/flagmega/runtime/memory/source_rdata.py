# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load source-composed rdata directly into the unchanged dense device ABI."""

from __future__ import annotations

import ctypes as ctypes
from math import prod
from pathlib import Path

from flagmega.artifacts.source_layout import component_layouts, source_file
from flagmega.errors import ArtifactError
from flagmega.runtime.memory.source_bank_storage import BANK_STREAM_CHUNK_BYTES as BANK_STREAM_CHUNK_BYTES
from flagmega.runtime.memory.source_bank_storage import SOURCE_COPY_CHUNK_BYTES as SOURCE_COPY_CHUNK_BYTES
from flagmega.runtime.memory.source_bank_storage import _contiguous_source_copy as _contiguous_source_copy
from flagmega.runtime.memory.source_bank_storage import _copy_source_bytes as _copy_source_bytes
from flagmega.runtime.memory.source_bank_storage import _MappedBankPointer as _MappedBankPointer
from flagmega.runtime.memory.source_bank_storage import _PinnedBankArena as _PinnedBankArena
from flagmega.runtime.memory.source_bank_storage import (
    _ReadonlyRegistrationUnsupportedError as _ReadonlyRegistrationUnsupportedError,
)
from flagmega.runtime.memory.source_bank_storage import _RegisteredFile as _RegisteredFile
from flagmega.runtime.memory.source_bank_storage import byte_addresses as byte_addresses
from flagmega.runtime.memory.source_expert_bank import _adjust_victims_for_resident as _adjust_victims_for_resident
from flagmega.runtime.memory.source_expert_bank import _maybe_repack_for_kv_borrowing as _maybe_repack_for_kv_borrowing
from flagmega.runtime.memory.source_expert_bank import load_expert_bank as load_expert_bank

PINNED_SOURCE_LIMIT = 1024 * 1024 * 1024



CUDA_ERROR_NOT_SUPPORTED = 801

def load_source_rdata(root, index, module, *, chip, device, pool=None, buffer_ids=None):
    """Read only physical chunks; fuse virtual views with the required H2D copy.

    The caller verifies payloads before invoking this loader. CPU is an
    explicitly selected reference target, never a CUDA failure fallback.
    """
    import numpy as np
    import torch

    from flagmega.ir import verify_buffer_plan
    from flagmega.runtime.memory.source_rdata_gather import _copy_packed_source_chunks, _materialize_device_sources
    root = Path(root)
    target = torch.device(device)
    size = int(index["segment_nbytes"])
    shared = pool is not None
    if shared:
        if (not isinstance(pool, torch.Tensor) or pool.dtype != torch.uint8
                or tuple(pool.shape) != (size,) or pool.device != target or not pool.is_contiguous()):
            raise ArtifactError("Readonly destination must be a matching contiguous byte pool.")
    else:
        pool = torch.zeros(size, dtype=torch.uint8, device=target)
    entries = {entry["buffer"]: entry for entry in index["entries"]}
    selected = set(entries) if buffer_ids is None else set(buffer_ids)
    if selected - set(entries):
        raise ArtifactError("Readonly selection contains an unknown entry.")
    buffers = verify_buffer_plan(module).buffer_map
    programs = [p for p in index["programs"] if p["buffer"] in selected]
    host = torch.from_file(str(root / index["image"]), shared=False, size=index["nbytes"], dtype=torch.uint8)
    _copy_packed_source_chunks(shared, buffer_ids, index, selected, buffers, chip, pool, host, size)
    if target.type == "cpu":
        sources = [np.memmap(source_file(root, source), dtype=np.uint8, mode="r") for source in index["sources"]]
        try:
            output = pool.numpy()
            for program in programs:
                for offset, shape, maps in component_layouts(buffers[program["buffer"]], chip):
                    for start in range(0, prod(shape), 1024 * 1024):
                        count = min(1024 * 1024, prod(shape) - start)
                        child, addresses, valid = byte_addresses(program, shape, maps, start, count)
                        piece = np.zeros(count, dtype=np.uint8)
                        for i, operand in enumerate(program["operands"]):
                            selected = valid & (child == i)
                            piece[selected] = sources[operand["source"]][operand["offset"] + addresses[selected]]
                        output[offset + start:offset + start + count] = piece
            return pool
        finally:
            for mm in sources:
                mm._mmap.close()
    if target.type != "cuda":
        raise ArtifactError(f"Source-composed rdata does not support device {target}.")
    source_views = {}

    def source_view(source):
        if source not in source_views:
            descriptor = index["sources"][source]
            source_views[source] = torch.from_file(
                str(source_file(root, descriptor)), shared=False,
                size=descriptor["nbytes"], dtype=torch.uint8)
        return source_views[source]

    _materialize_device_sources(torch, target, programs, buffers, chip, index, size, pool, source_view, np, root)
    return pool
