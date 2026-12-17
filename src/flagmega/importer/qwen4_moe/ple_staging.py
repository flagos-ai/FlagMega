# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Read checkpoint-native n-gram rows into the Qwen4 decode input."""

import os
from bisect import bisect_right
from collections.abc import Sequence

from flagmega.errors import ImporterError
from flagmega.ir.host_staging_schema import (
    HOST_STAGING_DIMENSIONS,
    build_host_staging_metadata,
    read_ngram_table,
)
from flagmega.ir.host_staging_schema import (
    packed_ngram_row_bytes as _compat_packed_ngram_row_bytes,
)

packed_ple_row_bytes = _compat_packed_ngram_row_bytes


def _read_ple_table(checkpoint, config, model_prefix, layer):
    prefix = f"{model_prefix}layers.{layer}.ple.ple_embedding."
    return read_ngram_table(
        checkpoint, prefix, ngram_size=config.ngram_size, heads=config.ngram_heads,
        embedding_width=config.ple_embed_dim, shard_count=config.split_ngram_parts,
        packed_key=prefix + "weight" if checkpoint.config.get("gguf") else None,
    )


def build_ple_host_staging_metadata(
    checkpoint, config, model_prefix: str, ple_layer_ids: Sequence[int]
) -> dict[str, object]:
    """Describe checkpoint-backed rows in the same order as the decode ABI."""
    tables = [_read_ple_table(checkpoint, config, model_prefix, layer - 1) for layer in ple_layer_ids]
    dimensions = {name: int(getattr(config, name)) for name in HOST_STAGING_DIMENSIONS}
    return build_host_staging_metadata(
        dimensions, tables, packed=bool(checkpoint.config.get("gguf")), embedding_width=config.ple_embed_dim,
    )


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    def int64(value):
        return (value + (1 << 63)) % (1 << 64) - (1 << 63)

    mixed = int64(token * multipliers[0])
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= int64((eos if boundary else previous) * multipliers[position])
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend(mixed % sizes[i] + offsets[i] for i in range(begin, end))
    return rows


class PleHostTable:
    """Gather rows with byte-range reads from the original checkpoint."""

    def __init__(self, checkpoint, config, model_prefix, layer, *, pin_memory=False):
        import torch

        self.config = config
        self._files = {}
        table = _read_ple_table(checkpoint, config, model_prefix, layer)
        self.multipliers, self.sizes, self.offsets = table.multipliers, table.sizes, table.offsets
        self.row_width = config.ple_embed_dim // config.ngram_heads
        self.row_bytes = table.row_bytes
        spans, ends = zip(*table.shards, strict=True)
        self.ranges, self.shard_ends = list(spans), ends
        if checkpoint.config.get("gguf"):
            self.host = torch.empty((config.ngram_heads, self.row_bytes), dtype=torch.uint8, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.numpy()).cast("B")
        else:
            self.host = torch.empty((1, config.ple_embed_dim), dtype=torch.bfloat16, pin_memory=pin_memory)
            self._host_bytes = memoryview(self.host.view(torch.uint8).numpy()).cast("B")

    def gather(self, token, context):
        if (len(context) != self.config.ngram_size - 1
                or any(type(value) is not int or not 0 <= value < self.config.vocab_size
                       for value in (*context, token))):
            raise ValueError("Qwen4 PLE requires a current token and a complete, valid token history.")
        rows = ngram_rows(token, context, eos=self.config.eos_token_id, multipliers=self.multipliers,
                          sizes=self.sizes, offsets=self.offsets, heads_per_ngram=self.config.heads_per_ngram)
        for head, row in enumerate(rows):
            shard = bisect_right(self.shard_ends, row)
            local = row - (self.shard_ends[shard - 1] if shard else 0)
            source = self.ranges[shard]
            if source.path not in self._files:
                self._files[source.path] = os.open(source.path, os.O_RDONLY)
            payload = os.pread(self._files[source.path], self.row_bytes, source.offset + local * self.row_bytes)
            if len(payload) != self.row_bytes:
                raise ImporterError(f"Short PLE row read from {source.path}.")
            self._host_bytes[head * self.row_bytes:(head + 1) * self.row_bytes] = payload
        return self.host

    def close(self):
        for fd in self._files.values():
            os.close(fd)
        self._files.clear()
