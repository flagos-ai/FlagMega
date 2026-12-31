# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Memory-mapped GGUF embedding and n-gram table stores."""

from __future__ import annotations

import mmap
import os
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from flagmega.errors import ImporterError
from flagmega.runtime.memory.host_tables.gguf_decoding import (
    _WIN32_PREFETCH,
    _dequantize_rows,
    _row_bytes,
    _system_ram_gb,
    _win32_prefetch_rows,
)
from flagmega.runtime.memory.host_tables.ngram_hash import gguf_ngram_rows as ngram_rows


class PleGgufHostTable:
    """Lazy byte-range reader for large GGUF `per_layer_token_embd.weight` tables."""

    def __init__(self, metadata: Mapping[str, object], *, path: str | Path | None = None) -> None:
        source_path = Path(path) if path is not None else Path(str(metadata["gguf_path"]))
        if not source_path.is_file():
            raise ImporterError(f"PLE GGUF table file not found: {source_path}")
        self.path = source_path.resolve()
        self.quant_type = str(metadata["quant_type"])
        self.data_offset = int(metadata["data_offset"])
        self.num_rows = int(metadata["num_rows"])
        self.row_dim = int(metadata["row_dim"])
        self.ngram_size = int(metadata["ngram_size"])
        self.heads_per_ngram = int(metadata["heads_per_ngram"])
        self.n_heads = int(metadata["n_heads"])
        self.embed_dim = int(metadata["embed_dim"])
        self.eos_token_id = int(metadata["eos_token_id"])
        self.multipliers = tuple(int(x) for x in metadata["layer_multipliers"])
        self.offsets = tuple(int(x) for x in metadata["head_offsets"])
        self.sizes = tuple(int(x) for x in metadata["head_vocab_sizes"])
        self.row_nbytes = _row_bytes(self.quant_type, self.row_dim)
        if self.n_heads * self.row_dim != self.embed_dim:
            raise ImporterError("PLE embed_dim does not match n_heads * row_dim.")
        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self._table: np.ndarray | None = None
        self._io_pool: ThreadPoolExecutor | None = None
        self._cache_keys: np.ndarray | None = None
        self._cache_vals: np.ndarray | None = None
        self._cache_mask: np.uint64 = np.uint64(0)
        self.cache_hits: int = 0
        self.cache_misses: int = 0
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            total_bytes = self.num_rows * self.row_nbytes
            if self.data_offset + total_bytes <= len(self._mm):
                self._table = np.frombuffer(
                    self._mm,
                    dtype=np.uint8,
                    count=total_bytes,
                    offset=self.data_offset,
                ).reshape(self.num_rows, self.row_nbytes)
        except (OSError, ValueError):
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            self._table = None
        # Compact packed hot-row cache (default 48 MiB on <=32 GiB RAM; 512 MiB on >=40 GiB RAM -> 5.6M Q5_0 rows).
        # Only allocated for large multi-GB tables (> 16 MiB) so tiny unit-test tables stay near-zero RAM.
        default_cache_mb = "512" if _system_ram_gb() >= 40.0 else "48"
        cache_mb = int(os.environ.get("FLAGMEGA_PLE_CACHE_MB", default_cache_mb))
        if cache_mb > 0 and self.num_rows * self.row_nbytes > (16 << 20):
            slot_bytes = 8 + self.row_nbytes
            max_slots = (cache_mb << 20) // slot_bytes
            n_slots = 1
            while (n_slots << 1) <= max_slots and (n_slots << 1) <= self.num_rows:
                n_slots <<= 1
            if n_slots >= 1024:
                self._cache_keys = np.full(n_slots, -1, dtype=np.int64)
                self._cache_vals = np.empty((n_slots, self.row_nbytes), dtype=np.uint8)
                self._cache_mask = np.uint64(n_slots - 1)

    def _gather_mmap_rows(self, idx: np.ndarray) -> np.ndarray:
        tbl = self._table
        assert tbl is not None
        # Batch-issue concurrent NVMe page faults on Windows via PrefetchVirtualMemory
        # (cuts 16-row cold decode PLE from ~2.7 ms QD=1 to ~0.4 ms QD=16, zero extra RAM, bit-exact).
        if _WIN32_PREFETCH is not None and idx.size >= 2 and self.num_rows * self.row_nbytes > (16 << 20):
            _win32_prefetch_rows(int(tbl.ctypes.data), idx, self.row_nbytes)
        # For multi-token prefill chunks on 32 GB machines where the 13.1 GiB PLE table spills
        # to NVMe SSD, parallelizing mmap gathers across 16 worker threads drives NVMe at QD=16
        # instead of QD=1 (5-10x faster cold SSD page-fault throughput, zero extra RAM, bit-exact).
        if idx.size >= 512:
            if self._io_pool is None:
                self._io_pool = ThreadPoolExecutor(max_workers=16)
            out = np.empty((idx.size, self.row_nbytes), dtype=np.uint8)
            n_chunks = 16
            step = (idx.size + n_chunks - 1) // n_chunks
            def _gather_slice(start: int, stop: int) -> None:
                out[start:stop] = tbl[idx[start:stop]]
            futs = [
                self._io_pool.submit(_gather_slice, s, min(s + step, idx.size))
                for s in range(0, idx.size, step)
            ]
            for f in futs:
                f.result()
            return out
        return np.ascontiguousarray(tbl[idx])

    def _read_rows_raw(self, row_ids: Sequence[int]) -> bytes:
        if self._table is not None:
            idx = np.asarray(row_ids, dtype=np.int64)
            if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= self.num_rows):
                bad = int(idx[(idx < 0) | (idx >= self.num_rows)][0])
                raise ImporterError(f"PLE row index {bad} out of range [0, {self.num_rows}).")
            if self._cache_keys is not None and idx.size > 0:
                slots = (idx.astype(np.uint64) * np.uint64(2654435761)) & self._cache_mask
                hit = self._cache_keys[slots] == idx
                n_hit = int(hit.sum())
                self.cache_hits += n_hit
                self.cache_misses += int(idx.size - n_hit)
                if n_hit == idx.size:
                    return np.ascontiguousarray(self._cache_vals[slots])
                out = np.empty((idx.size, self.row_nbytes), dtype=np.uint8)
                if n_hit > 0:
                    out[hit] = self._cache_vals[slots[hit]]
                miss_pos = np.flatnonzero(~hit)
                miss_idx = idx[miss_pos]
                missed = self._gather_mmap_rows(miss_idx)
                out[miss_pos] = missed
                miss_slots = slots[miss_pos]
                self._cache_keys[miss_slots] = miss_idx
                self._cache_vals[miss_slots] = missed
                return out
            return self._gather_mmap_rows(idx)
        buf = bytearray(len(row_ids) * self.row_nbytes)
        mv = memoryview(buf)
        fh = self._fh
        base = self.data_offset
        stride = self.row_nbytes
        for i, row in enumerate(row_ids):
            if not 0 <= row < self.num_rows:
                raise ImporterError(f"PLE row index {row} out of range [0, {self.num_rows}).")
            fh.seek(base + row * stride)
            chunk = fh.read(stride)
            if len(chunk) != stride:
                raise ImporterError(f"Short read from PLE table {self.path} at row {row}.")
            mv[i * stride:(i + 1) * stride] = chunk
        return bytes(buf)

    def gather_tokens(
        self,
        tokens: Sequence[int],
        history: Sequence[int],
        *,
        pad_to: int | None = None,
    ):
        """Gather `[T_out, embed_dim]` FP32 PLE rows for a decode token or prefill chunk."""
        import torch

        n_tokens = len(tokens)
        if n_tokens <= 0:
            raise ValueError("PLE gather requires at least one token.")
        total = n_tokens if pad_to is None else int(pad_to)
        if total < n_tokens:
            raise ValueError(f"PLE pad_to={total} is smaller than {n_tokens} tokens.")
        row_ids: list[int] = []
        prefix = list(history[-(self.ngram_size - 1):]) if self.ngram_size > 1 else []
        for tok in tokens:
            row_ids.extend(
                ngram_rows(
                    int(tok),
                    prefix,
                    eos=self.eos_token_id,
                    multipliers=self.multipliers,
                    sizes=self.sizes,
                    offsets=self.offsets,
                    heads_per_ngram=self.heads_per_ngram,
                )
            )
            if self.ngram_size > 1:
                prefix.append(int(tok))
                if len(prefix) > self.ngram_size - 1:
                    prefix.pop(0)
        raw = self._read_rows_raw(row_ids)
        arr = _dequantize_rows(raw, n_tokens * self.n_heads, self.row_dim, self.quant_type)
        arr = arr.reshape(n_tokens, self.embed_dim)
        if total > n_tokens:
            padded = np.empty((total, self.embed_dim), dtype=np.float32)
            padded[:n_tokens] = arr
            padded[n_tokens:] = arr[n_tokens - 1]
            arr = padded
        return torch.from_numpy(np.ascontiguousarray(arr))

    def gather_decode(self, token: int, history: Sequence[int]):
        return self.gather_tokens((int(token),), history, pad_to=1)

    def close(self) -> None:
        if getattr(self, "_io_pool", None) is not None:
            self._io_pool.shutdown(wait=False)
            self._io_pool = None
        self._cache_keys = None
        self._cache_vals = None
        self._table = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> PleGgufHostTable:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

class TokenEmbedGgufHostTable:
    """Lazy byte-range reader for GGUF `token_embd.weight` (~0.5 GiB saved from MCDM dmabuf)."""

    def __init__(self, metadata: Mapping[str, object], *, path: str | Path | None = None) -> None:
        source_path = Path(path) if path is not None else Path(str(metadata["gguf_path"]))
        if not source_path.is_file():
            raise ImporterError(f"Token embedding GGUF file not found: {source_path}")
        self.path = source_path.resolve()
        self.quant_type = str(metadata["quant_type"])
        self.data_offset = int(metadata["data_offset"])
        self.vocab_size = int(metadata["vocab_size"])
        self.hidden_size = int(metadata["hidden_size"])
        self.row_nbytes = _row_bytes(self.quant_type, self.hidden_size)
        self._fh = self.path.open("rb")
        self._mm: mmap.mmap | None = None
        self._table: np.ndarray | None = None
        try:
            self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
            total_bytes = self.vocab_size * self.row_nbytes
            if self.data_offset + total_bytes <= len(self._mm):
                self._table = np.frombuffer(
                    self._mm,
                    dtype=np.uint8,
                    count=total_bytes,
                    offset=self.data_offset,
                ).reshape(self.vocab_size, self.row_nbytes)
        except (OSError, ValueError):
            if self._mm is not None:
                self._mm.close()
                self._mm = None
            self._table = None

    def gather_tokens(self, tokens: Sequence[int], *, pad_to: int | None = None):
        """Gather `[T_out, hidden_size]` FP32 embeddings for a decode token or prefill chunk."""
        import torch

        n_tokens = len(tokens)
        if n_tokens <= 0:
            raise ValueError("Token embedding gather requires at least one token.")
        total = n_tokens if pad_to is None else int(pad_to)
        if total < n_tokens:
            raise ValueError(f"Token embedding pad_to={total} is smaller than {n_tokens} tokens.")
        if self._table is not None:
            if n_tokens == 1:
                tok = int(tokens[0])
                if not 0 <= tok < self.vocab_size:
                    raise ImporterError(f"Token ID {tok} out of range [0, {self.vocab_size}).")
                raw = self._table[tok : tok + 1]
            else:
                idx = np.asarray(tokens, dtype=np.int64)
                if int(idx.min()) < 0 or int(idx.max()) >= self.vocab_size:
                    bad = int(idx[(idx < 0) | (idx >= self.vocab_size)][0])
                    raise ImporterError(f"Token ID {bad} out of range [0, {self.vocab_size}).")
                raw = np.ascontiguousarray(self._table[idx])
        else:
            buf = bytearray(n_tokens * self.row_nbytes)
            mv = memoryview(buf)
            fh = self._fh
            base = self.data_offset
            stride = self.row_nbytes
            for i, tok in enumerate(tokens):
                row = int(tok)
                if not 0 <= row < self.vocab_size:
                    raise ImporterError(f"Token ID {row} out of range [0, {self.vocab_size}).")
                fh.seek(base + row * stride)
                chunk = fh.read(stride)
                if len(chunk) != stride:
                    raise ImporterError(f"Short read from token embedding {self.path} at row {row}.")
                mv[i * stride:(i + 1) * stride] = chunk
            raw = bytes(buf)
        arr = _dequantize_rows(raw, n_tokens, self.hidden_size, self.quant_type)
        if total > n_tokens:
            padded = np.empty((total, self.hidden_size), dtype=np.float32)
            padded[:n_tokens] = arr
            padded[n_tokens:] = arr[n_tokens - 1]
            arr = padded
        return torch.from_numpy(np.ascontiguousarray(arr))

    def gather_decode(self, token: int):
        return self.gather_tokens((int(token),), pad_to=1)

    def close(self) -> None:
        self._table = None
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> TokenEmbedGgufHostTable:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
