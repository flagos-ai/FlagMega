# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded, byte-preserving tensor copies for transformed readonly sources."""

from math import prod

from flagmega.runtime.memory.source_bank_storage import byte_addresses

# Index arrays use int64. Bound the working set separately from direct file
# copies, which need no index arithmetic or intermediate allocation.
_GATHER_CHUNK_BYTES = 1024 * 1024


def copy_source_bytes(pool, source_view, program, layouts):
    """Gather bytes from file-backed tensors and synchronously copy each chunk."""
    import torch

    for offset, shape, maps in layouts:
        size = prod(shape)
        for start in range(0, size, _GATHER_CHUNK_BYTES):
            count = min(_GATHER_CHUNK_BYTES, size - start)
            child, addresses, valid = byte_addresses(program, shape, maps, start, count)
            piece = torch.zeros(count, dtype=torch.uint8, device="cpu")
            for index, operand in enumerate(program["operands"]):
                selected = valid & (child == index)
                if selected.any():
                    indices = torch.from_numpy(operand["offset"] + addresses[selected])
                    piece[torch.from_numpy(selected)] = source_view(operand["source"]).index_select(0, indices)
            pool.narrow(0, offset + start, count).copy_(piece, non_blocking=False)
