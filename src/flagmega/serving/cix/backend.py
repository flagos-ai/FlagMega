# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native CIX CPU backend for the fixed Qwen4-35B Q4_0 ABI."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

from flagmega.runtime.backends.cpp.library import _CppPackageLibrary
from flagmega.serving.sampling import SamplingConfig, sample_logits

_ALIGN = 64
_WORKER_COUNT = 8
_EXECUTION_POLICY = "cpu-worker/v1"
_EXECUTION_CONTRACT = {"execution_policy": _EXECUTION_POLICY, "worker_count": _WORKER_COUNT}
_BUCKETS = (512, 128, 32, 8, 1)
_BUCKET_PATHS: tuple[tuple[int, str], ...] = (
    (512, "buckets/prefill512/libflagmega_generated.so"),
    (128, "buckets/prefill128/libflagmega_generated.so"),
    (32, "buckets/prefill32/libflagmega_generated.so"),
    (8, "buckets/prefill8/libflagmega_generated.so"),
    (1, "libflagmega_generated.so"),
)
_MAX_ROWS = 512
_PLE_HEADS = 16
_PLE_ROW_BYTES = 72
_PLE_TABLE_ROWS = 160_003_584
_GDN_CONV_BYTES = 1_474_560
_GDN_REC_BYTES = 62_914_560
_KV_CACHE_BYTES = 41_943_040
_PLE_STATE_BYTES = 294_912
_MAX_WORKSPACE_BYTES = 29_655_040 * _WORKER_COUNT
_MAX_BLOCK_LOCAL_BYTES = 33_558_528 * _WORKER_COUNT


def _aligned_array(shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    dt = np.dtype(dtype)
    nbytes = int(np.prod(shape)) * dt.itemsize
    raw = np.zeros(nbytes + _ALIGN - 1, dtype=np.uint8)
    offset = (-raw.ctypes.data) % _ALIGN
    return raw[offset : offset + nbytes].view(dt).reshape(shape)


def _ple_field(meta: Mapping[str, Any], key: str) -> Any:
    return meta[key] if key in meta else meta[f"ple.{key}"]


class CixBackend:
    """CPU backend directly driving the 5 Qwen4-35B Q4_0 bucket DSOs."""

    capacity = 2048
    vocab_size = 248320
    num_layers = 40
    supports_prefix_reuse = False
    supports_incremental_prefill = True
    allow_fast_tokenizer_fallback = True

    def __init__(self, root: Path | str, *, sampling: SamplingConfig | None = None) -> None:
        self._root = Path(root)
        self._sampling = SamplingConfig() if sampling is None else sampling
        if not isinstance(self._sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig")
        self._generator = self._make_generator(self._sampling)
        self._history: list[int] = []
        self._closed = False
        self._programs: dict[int, _CppPackageLibrary] = {}
        self._rdata: np.memmap | None = None
        self._ple_table: np.memmap | None = None
        self._arg_ptrs: tuple[int, ...] = ()
        self._states: tuple[np.ndarray, ...] = ()
        self._workspace: np.ndarray | None = None
        self._block_local_data: np.ndarray | None = None
        self._logits_np: np.ndarray | None = None
        self._logits: torch.Tensor | None = None
        self._launch_executor: ThreadPoolExecutor | None = None
        try:
            self._init_ple(self._root / "assets/host_tables/ple.json")
            self._rdata = np.memmap(self._root / "assets/rdata.bin", mode="r", dtype=np.uint8)
            self._ple_table = np.memmap(
                self._root / "assets/host_tables/0000.bin",
                mode="r",
                dtype=np.uint8,
                shape=(_PLE_TABLE_ROWS, _PLE_ROW_BYTES),
            )
            self._init_buffers()
            for rows, rel_path in _BUCKET_PATHS:
                self._programs[rows] = _CppPackageLibrary(
                    self._root / rel_path,
                    expected_arguments=16,
                    abi_version=1,
                    execution_contract=_EXECUTION_CONTRACT,
                    worker_count=_WORKER_COUNT,
                )
            # Pin all C++ DSO launches to a single long-lived thread; invoking
            # bucket DSOs from distinct per-request HTTP threads aborts on-board.
            self._launch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="cix-launch",
            )
        except Exception:
            self.close()
            raise

    def _init_ple(self, path: Path) -> None:
        meta = json.loads(path.read_text(encoding="utf-8"))
        self._ple_ngram = int(_ple_field(meta, "ngram_size"))
        self._ple_per_gram = int(_ple_field(meta, "heads_per_ngram"))
        self._ple_eos = int(_ple_field(meta, "eos_token_id"))
        self._ple_mult = [int(x) for x in _ple_field(meta, "layer_multipliers")]
        self._ple_off = [int(x) for x in _ple_field(meta, "head_offsets")]
        self._ple_vocab = [int(x) for x in _ple_field(meta, "head_vocab_sizes")]
        heads = (self._ple_ngram - 1) * self._ple_per_gram
        if (
            self._ple_ngram < 2
            or heads != _PLE_HEADS
            or len(self._ple_mult) < self._ple_ngram
            or len(self._ple_off) != _PLE_HEADS
            or len(self._ple_vocab) != _PLE_HEADS
        ):
            raise ValueError(f"Invalid PLE metadata in {path}")

    def _init_buffers(self) -> None:
        self._input_ids = _aligned_array((_MAX_ROWS,), np.int32)
        self._ple_rows = _aligned_array((_MAX_ROWS, _PLE_HEADS), np.int32)
        self._ple_table_rows = _aligned_array((_MAX_ROWS * _PLE_HEADS, _PLE_ROW_BYTES), np.uint8)
        gdn_conv = _aligned_array((_GDN_CONV_BYTES,), np.uint8)
        gdn_rec = _aligned_array((_GDN_REC_BYTES,), np.uint8)
        kv_cache = _aligned_array((_KV_CACHE_BYTES,), np.uint8)
        ple_state = _aligned_array((_PLE_STATE_BYTES,), np.uint8)
        self._states = (gdn_conv, gdn_rec, kv_cache, ple_state)
        self._qsl = _aligned_array((2,), np.int32)
        self._seq_lens = _aligned_array((1,), np.int32)
        self._slot_mapping = _aligned_array((1,), np.int64)
        self._block_table = _aligned_array((1, 1), np.int32)
        self._logits_np = _aligned_array((1, self.vocab_size), np.float32)
        self._logits = torch.from_numpy(self._logits_np)
        self._next_token = _aligned_array((1,), np.int32)
        self._workspace = _aligned_array((_MAX_WORKSPACE_BYTES,), np.uint8)
        self._block_local_data = _aligned_array((_MAX_BLOCK_LOCAL_BYTES,), np.uint8)
        assert self._rdata is not None
        args = (
            self._input_ids,
            self._ple_rows,
            self._ple_table_rows,
            gdn_conv,
            gdn_rec,
            kv_cache,
            self._qsl,
            self._seq_lens,
            self._slot_mapping,
            self._block_table,
            ple_state,
            self._logits_np,
            self._next_token,
            self._rdata,
            self._workspace,
            self._block_local_data,
        )
        self._arg_ptrs = tuple(int(buf.ctypes.data) for buf in args)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("CixBackend is closed")

    def _validate_token(self, token: int) -> int:
        if isinstance(token, bool) or not isinstance(token, int):
            raise TypeError("token must be an int")
        if not 0 <= token < self.vocab_size:
            raise ValueError(f"token {token} out of range [0, {self.vocab_size})")
        return token

    def _fill_ple(self, rows: int, tokens: list[int]) -> None:
        ngram, per_gram, eos = self._ple_ngram, self._ple_per_gram, self._ple_eos
        mult, off, vocab = self._ple_mult, self._ple_off, self._ple_vocab
        mask = (1 << 64) - 1
        window = self._history[-(ngram - 1) :] if ngram > 1 else []
        hashed: list[list[int]] = []
        for token in tokens:
            window.append(token)
            ctx = [token]
            cut = False
            wlen = len(window)
            for s in range(1, ngram):
                prev = window[-1 - s] if wlen > s and not cut else None
                cut = cut or prev is None or prev == eos
                ctx.append(eos if cut else prev)
            row: list[int] = []
            for n in range(2, ngram + 1):
                mixed = (ctx[0] * mult[0]) & mask
                for j in range(1, n):
                    mixed ^= (ctx[j] * mult[j]) & mask
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    h = base + g
                    row.append(mixed % vocab[h] + off[h])
            hashed.append(row)
        self._ple_rows[:rows] = hashed
        assert self._ple_table is not None
        flat = self._ple_rows[:rows].reshape(-1)
        np.take(self._ple_table, flat, axis=0, out=self._ple_table_rows[: rows * _PLE_HEADS])
        # The program indexes the compact gathered rows, not the global PLE table.
        flat[:] = np.arange(flat.size, dtype=np.int32)

    def _run_bucket(self, rows: int, tokens: list[int]) -> None:
        pos = len(self._history)
        self._input_ids[:rows] = tokens
        self._fill_ple(rows, tokens)
        self._qsl[0] = 0
        self._qsl[1] = rows
        self._seq_lens[0] = pos
        self._slot_mapping[0] = pos
        self._block_table[0, 0] = 0
        assert self._launch_executor is not None
        # Dispatch synchronously to the dedicated launch thread so native DSO
        # state remains bound to one thread across HTTP requests.
        self._launch_executor.submit(self._programs[rows].launch, self._arg_ptrs, 0).result()
        self._history.extend(tokens)

    @property
    def length(self) -> int:
        return len(self._history)

    @property
    def sampling(self) -> SamplingConfig:
        return self._sampling

    @property
    def logits(self) -> torch.Tensor:
        self._ensure_open()
        assert self._logits is not None
        return self._logits

    @staticmethod
    def _make_generator(sampling: SamplingConfig) -> torch.Generator | None:
        if sampling.seed is None:
            return None
        generator = torch.Generator("cpu")
        generator.manual_seed(sampling.seed)
        return generator

    def set_sampling(self, sampling: SamplingConfig) -> None:
        if not isinstance(sampling, SamplingConfig):
            raise TypeError("sampling must be a SamplingConfig")
        self._sampling = sampling
        self._generator = self._make_generator(sampling)

    def append(self, token: int) -> None:
        self._ensure_open()
        tok = self._validate_token(token)
        if len(self._history) >= self.capacity:
            raise ValueError(f"Sequence length exceeds capacity {self.capacity}")
        self._run_bucket(1, [tok])

    def prefill(self, tokens: Iterable[int]) -> None:
        self._ensure_open()
        batch = [self._validate_token(tok) for tok in tokens]
        if not batch:
            raise ValueError("prefill requires at least one token")
        if len(self._history) + len(batch) > self.capacity:
            raise ValueError(f"Sequence length exceeds capacity {self.capacity}")
        offset = 0
        total = len(batch)
        while offset < total:
            remaining = total - offset
            for bucket in _BUCKETS:
                if remaining >= bucket:
                    self._run_bucket(bucket, batch[offset : offset + bucket])
                    offset += bucket
                    break

    def sample(self) -> int:
        self._ensure_open()
        if not self._history:
            raise RuntimeError("Cannot sample from an empty sequence")
        assert self._logits is not None
        return int(sample_logits(self._logits[0], self._sampling, generator=self._generator))

    def reset(self) -> None:
        self._ensure_open()
        for state in self._states:
            state.fill(0)
        assert self._logits_np is not None
        self._logits_np.fill(0)
        self._next_token.fill(0)
        self._history.clear()
        self._generator = self._make_generator(self._sampling)

    def rewind(self, length: int) -> None:
        self._ensure_open()
        if isinstance(length, bool) or not isinstance(length, int):
            raise TypeError("length must be an int")
        if not 0 <= length <= len(self._history):
            raise ValueError(f"rewind length {length} out of range [0, {len(self._history)}]")
        if length == len(self._history):
            return
        prefix = self._history[:length]
        self.reset()
        if prefix:
            self.prefill(prefix)

    def synchronize(self) -> None:
        return None

    def info(self) -> dict[str, Any]:
        return {
            "backend": "cix",
            "root": str(self._root),
            "capacity": self.capacity,
            "vocab_size": self.vocab_size,
            "num_layers": self.num_layers,
            "length": len(self._history),
            "buckets": list(_BUCKETS),
            "worker_count": _WORKER_COUNT,
            "execution_policy": _EXECUTION_POLICY,
            "supports_prefix_reuse": self.supports_prefix_reuse,
            "closed": self._closed,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        executor = getattr(self, "_launch_executor", None)
        self._launch_executor = None
        try:
            if executor is not None:
                # Drain any in-flight DSO launch before releasing buffers/mmaps.
                executor.shutdown(wait=True)
        finally:
            self._programs.clear()
            self._arg_ptrs = ()
            for attr in ("_rdata", "_ple_table"):
                arr = getattr(self, attr, None)
                if arr is not None:
                    mmap = getattr(arr, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
                    setattr(self, attr, None)
            self._states = ()
            self._workspace = None
            self._block_local_data = None
            self._logits = None
            self._logits_np = None
            self._history.clear()
