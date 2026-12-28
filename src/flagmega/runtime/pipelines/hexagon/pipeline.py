# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Execute compiled split-artifact Hexagon pipelines."""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from flagmega.runtime.pipelines.hexagon.parts import (
    _artifact_target,
    _run_pipeline_chain,
    _wire_session_chains,
)
from flagmega.runtime.pipelines.hexagon.prefill import HexagonPipelinePrefill
from flagmega.runtime.pipelines.hexagon.sessions import HexagonPipelineSessions


class HexagonPipelineRuntime(HexagonPipelineSessions, HexagonPipelinePrefill):
    """The serving backend interface (append/sample/rewind/reset/info/close) on cDSP sessions."""


    def __init__(self, parts, *, prefill=(), session_groups=None, ple_checkpoint=None,
                 host_embedding_checkpoint=None, overflow_parts=()):
        """``parts``: pipelined artifact directories in order, or (artifact, library)
        pairs; ``prefill``: optional prefill chunk artifacts, one per part, or
        several such sets (one chunk size each). ``session_groups``: optional
        partition of part indices sharing one cDSP session each (e.g. ``[[0, 1], [2, 3]]``
        or ``[(lib_path, [0, 1]), ...]``); within a group of k parts, the shared
        multi-program library links [decode_0..decode_{k-1}, prefill0_0..prefill0_{k-1}, ...],
        maps all rdata pools before any states, and chains consecutive parts in one FastRPC call."""

        started = time.perf_counter()
        self.parts = []
        self._owned_sessions = []
        prefill = list(prefill)
        sets = [prefill] if prefill and isinstance(prefill[0], (str, Path)) else [list(s) for s in prefill]
        w8_mb_env = os.environ.get("FLAGMEGA_HEXAGON_W8A8_CACHE_MB")
        w8_env = os.environ.get("FLAGMEGA_HEXAGON_W8A8_HMX")
        if w8_env is None:
            first = parts[0] if isinstance(parts[0], (str, Path)) else parts[0][0]
            w8_enable = _artifact_target(first) == "hexagon-v81" or w8_mb_env is not None
        else:
            w8_enable = (w8_env == "1") or (w8_mb_env is not None)
        self._dynamic_rdata_sessions: list[tuple[Any, list[Any]]] = []
        self._rdata_is_delayed: bool = os.environ.get("FLAGMEGA_HEXAGON_DELAYED_MMAP") == "1"
        self._w8_rdata_by_session: dict[int, list[Any]] = {}
        try:
            if any(len(artifacts) != len(parts) for artifacts in sets):
                raise ValueError("Prefill artifacts must match the decode parts one to one.")
            parsed_parts = [
                (Path(p), None) if isinstance(p, (str, Path))
                else (Path(p[0]), Path(p[1]) if p[1] is not None else None)
                for p in parts
            ]
            if session_groups is None:
                self._init_per_part_sessions(parsed_parts, sets)
            else:
                self._init_shared_sessions(
                    parsed_parts, sets, session_groups, w8_enable, overflow_parts
                )
        except BaseException:
            for part in [*self.parts, *(p for c in getattr(self, "prefill_sets", {}).values() for ch in c for p in ch)]:
                if part is not None:
                    part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise

        def layers_of(part):
            return tuple(part.metadata.get("imported_layer_indices", ()))

        if (0 in self.prefill_sets or 1 in self.prefill_sets
                or any(len(chains) != 1 for chains in self.prefill_sets.values())
                or any([layers_of(p) for p in chain[0]] != [layers_of(p) for p in self.parts]
                       for chain in self.prefill_sets.values())):
            for part in [*(p for chains in self.prefill_sets.values() for c in chains for p in c), *self.parts]:
                part.close()
            for sess in self._owned_sessions:
                sess.close()
            raise ValueError("Each prefill set needs one chunk size of at least 2, distinct from the others, "
                             "and the decode parts' layers.")
        self.prefill_sets = {size: chains[0] for size, chains in sorted(self.prefill_sets.items(), reverse=True)}
        self.prefill_parts = [part for chain in self.prefill_sets.values() for part in chain]
        self.prefill_tokens = max(self.prefill_sets, default=0)
        self._decode_runs = _wire_session_chains(self.parts)
        self._prefill_runs = {size: _wire_session_chains(chain) for size, chain in self.prefill_sets.items()}
        unique_sessions = len({id(p.session) for p in self.parts if p.session is not None})
        self._keep_vtcm_flag = 2 if unique_sessions == 1 else 0
        self._register_w8a8_arenas(w8_enable, w8_mb_env)
        self.prefill_padding = bool(self.prefill_sets) and all(
            "valid-rows/v1" in part.manifest["codegen"].get("hexagon_launch_flags", ()) for part in self.prefill_parts)
        self.prefill_logits = bool(self.prefill_sets) and all(
            len(chain[-1].results) >= 2 for chain in self.prefill_sets.values())
        if (self.parts[0].first_name not in ("input_ids", "input_embeds")
                or any(p.first_name != "hidden" for p in self.parts[1:])):
            raise ValueError("A Hexagon pipeline starts at input_ids/input_embeds and continues with hidden states.")
        self.vocab_size = int(self.parts[-1].metadata["vocab_size"])
        layers = [index for part in self.parts for index in part.metadata.get("imported_layer_indices", ())]
        if layers != sorted(set(layers)):
            raise ValueError("Pipelined parts must cover distinct layers in order.")
        self.model = SimpleNamespace(state_config=SimpleNamespace(num_layers=len(layers)))
        self.history = []
        self.capacity = min(part.capacity for part in self.parts if part.capacity is not None)
        self.length, self.closed, self._has_logits = 0, False, False
        self._logits_view = None
        self._logits_source = None
        self._logits_synced = True
        self.token = None
        self._init_lazy_logits_and_host_tables(ple_checkpoint, host_embedding_checkpoint)
        self.load_ms = (time.perf_counter() - started) * 1000
        self.recomputed_tokens = 0
        self._warmup_and_profile()

    def _init_lazy_logits_and_host_tables(self, ple_checkpoint, host_embedding_checkpoint):
        self._lazy_logits_parts = set()
        if os.environ.get("FLAGMEGA_HEXAGON_LAZY_LOGITS", "1") == "1":
            for tail_part in [self.parts[-1], *(c[-1] for c in self.prefill_sets.values())]:
                if (
                    tail_part.session is not None
                    and len(tail_part.results) >= 2
                    and getattr(tail_part.session._host, "fmh_sync_range", None) is not None
                ):
                    tail_part.session.set_host_access(tail_part.buffer(tail_part.results[0]), False)
                    self._lazy_logits_parts.add(id(tail_part))
        self._ple_table = None
        ple_meta = next((p.metadata.get("ple") for p in self.parts if p.metadata.get("ple")), None)
        if ple_meta is not None and any("ple_rows" in p.views for p in self.parts):
            from flagmega.runtime.memory.host_tables.gguf_tables import PleGgufHostTable
            self._ple_table = PleGgufHostTable(ple_meta, path=ple_checkpoint)
        self._host_embed_table = None
        if self.parts[0].first_name == "input_embeds":
            emb_meta = self.parts[0].metadata.get("host_embedding")
            if emb_meta is None:
                raise ValueError("input_embeds part requires host_embedding metadata.")
            from flagmega.runtime.memory.host_tables.gguf_tables import TokenEmbedGgufHostTable
            self._host_embed_table = TokenEmbedGgufHostTable(emb_meta, path=host_embedding_checkpoint)

    def _warmup_and_profile(self):
        started = time.perf_counter()
        self.append(0)
        self.reset()
        started_chunk = time.perf_counter()
        self.append(0)  # timed after the first launch (its weight layout)
        self.decode_cost = time.perf_counter() - started_chunk
        for size in self.prefill_sets:
            self.reset()
            self._prefill_chunk([0] * size)
        self.prefill_cost = {}
        for size in self.prefill_sets:
            self.reset()
            started_chunk = time.perf_counter()
            self._prefill_chunk([0] * size)
            self.prefill_cost[size] = time.perf_counter() - started_chunk
        self.reset()
        self.prepare_ms = (time.perf_counter() - started) * 1000
        self.prefill_chunks = 0

    @classmethod
    def load(cls, parts, **kwargs):
        for key in ("device", "cuda_graph", "warmups"):  # GPU options of the artifact backend
            kwargs.pop(key, None)
        return cls(parts, **kwargs)

    @property
    def logits(self):
        if not self._logits_synced and self._logits_source is not None:
            sess, buf = self._logits_source
            sess.sync_range(buf, 0, buf.nbytes, to_host=True)
            self._logits_synced = True
        return self._logits_view

    @logits.setter
    def logits(self, value):
        self._logits_view = value
        self._logits_source = None
        self._logits_synced = True

    def _record_logits(self, tail_part, value):
        self._logits_view = value
        if id(tail_part) in self._lazy_logits_parts:
            self._logits_source = (tail_part.session, tail_part.buffer(tail_part.results[0]))
            self._logits_synced = False
        else:
            self._logits_source = None
            self._logits_synced = True

    def _ensure_rdata_mode(self, delayed: bool) -> None:
        """Switch multi-part dense rdata between pinned (Decode: 0 us/tok) and delayed (Prefill: W8A8 VA)."""
        if not self._dynamic_rdata_sessions or self._rdata_is_delayed == delayed:
            return
        try:
            for sess, bufs in self._dynamic_rdata_sessions:
                for b in bufs:
                    sess.set_delayed(b, delayed)
            self._rdata_is_delayed = delayed
        except Exception:
            for sess, bufs in self._dynamic_rdata_sessions:
                for b in bufs:
                    with contextlib.suppress(Exception):
                        sess.set_delayed(b, True)
            self._rdata_is_delayed = True
            self._dynamic_rdata_sessions.clear()

    def append(self, token):
        import torch
        self._require_open()
        self._ensure_rdata_mode(False)
        if isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < self.vocab_size:
            raise ValueError("Token ID is outside the artifact vocabulary")
        if self.length >= self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        value = (
            self._host_embed_table.gather_decode(token)
            if self._host_embed_table is not None
            else torch.tensor([token], dtype=torch.int32)
        )
        ple_rows = self._ple_table.gather_decode(token, self.history) if self._ple_table is not None else None
        value, rest = _run_pipeline_chain(self._decode_runs, value, self._keep_vtcm_flag, ple_rows=ple_rows)
        self._record_logits(self.parts[-1], value)
        self.token = rest[0]
        self.length += 1
        self.history.append(token)
        self._has_logits = True

    def rewind(self, length):
        self._require_open()
        if not 0 <= length <= self.length:
            raise ValueError("Rewind length is outside the current prefix")
        if length == self.length:
            return
        # The GDN recurrent state cannot be rewound: recompute the prefix.
        prefix = self.history[:length]
        self.reset()
        for token in prefix:
            self.append(token)
        self.recomputed_tokens += len(prefix)


    def reset(self):
        self._require_open()
        for part in self.parts:
            part.reset()
        self.length, self._has_logits, self.history = 0, False, []

    def synchronize(self):
        return None

    def info(self):
        import torch
        self._require_open()
        unique_sessions = len({id(p.session) for p in self.parts if p.session is not None})
        return {"backend": "flagmega", "device": self.parts[0].target,
                "prefill": (f"chunks of {', '.join(map(str, self.prefill_sets))}" if self.prefill_sets
                            else "compiled_token_scan"),
                "vllm": False, "prefill_chunks": self.prefill_chunks,
                "gpu": f"Hexagon cDSP, {unique_sessions} FastRPC sessions ({len(self.parts)} parts)",
                "recomputed_tokens": self.recomputed_tokens,
                "sessions": unique_sessions, "capacity": self.capacity, "vocab_size": self.vocab_size,
                "parts": [{"artifact": str(p.artifact), "part": p.metadata.get("model_part", "full"),
                           "layers": list(p.metadata.get("imported_layer_indices", ())),
                           "rdata_bytes": p.manifest["rdata"]["nbytes"], "last_dsp_us": p.dsp_us,
                           "last_host_us": p.host_us} for p in self.parts],
                "numerics_profile": self.parts[0].metadata.get("numerics_profile"),
                "load_ms": self.load_ms, "torch": torch.__version__}

    def _require_open(self):
        if self.closed:
            raise ValueError("Generation backend is closed")

    def close(self):
        if not self.closed:
            if getattr(self, "_ple_table", None) is not None:
                self._ple_table.close()
                self._ple_table = None
            if getattr(self, "_host_embed_table", None) is not None:
                self._host_embed_table.close()
                self._host_embed_table = None
            for part in [*self.prefill_parts, *self.parts]:  # importers before owners
                part.close()
            for sess in getattr(self, "_owned_sessions", ()):
                sess.close()
            self.closed = True

