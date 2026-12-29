# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Submit compiler-produced prefill pipelines and compact valid rows."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

from flagmega.runtime.pipelines.hexagon.parts import _run_pipeline_chain

_PLE_PREFETCH_POOL: ThreadPoolExecutor | None = None


class HexagonPipelinePrefill:
    """Submit compiler-produced prefill pipelines and compact valid rows."""

    def _prefill_chunk(self, tokens, head=True, size=None, *, ple_rows=None):
        """``size``: the chunk program's rows, when larger than ``tokens`` (the rest padded)."""
        import torch
        self._ensure_rdata_mode(True)
        size = len(tokens) if size is None else size
        valid = len(tokens)
        # Padding repeats the last token (any vocabulary ID: the padded rows change no state).
        value = (
            self._host_embed_table.gather_tokens(tokens, pad_to=size)
            if self._host_embed_table is not None
            else torch.tensor(list(tokens) + [tokens[-1]] * (size - valid), dtype=torch.int32)
        )
        if ple_rows is None and self._ple_table is not None:
            ple_rows = self._ple_table.gather_tokens(tokens, self.history, pad_to=size)
        # Without head: the chunk's next-token logits are not read (a later chunk or token follows).
        value, rest = _run_pipeline_chain(
            self._prefill_runs[size], value, (0 if head else 1) | self._keep_vtcm_flag,
            valid=valid if valid < size else None, ple_rows=ple_rows)
        if self.prefill_logits:
            self._record_logits(self.prefill_sets[size][-1], value)
            self.token = rest[0]

    def _run_prefill_plan(self, tokens, plan):
        """Execute a sequence of `(start, end, size, head)` prefill chunks, overlapping chunk c+1's
        PLE n-gram lookup on host CPU/NVMe with chunk c's Hexagon NPU execution."""
        global _PLE_PREFETCH_POOL
        self.last_prefill_dsp_us = 0.0
        if not plan:
            return
        ple_table = getattr(self, "_ple_table", None)
        if ple_table is None or len(plan) <= 1 or os.environ.get("FLAGMEGA_PLE_ASYNC_PREFETCH", "1") == "0":
            for start, end, size, head in plan:
                self.history = tokens[:start]
                self._prefill_chunk(tokens[start:end], head=head, size=size)
                self.last_prefill_dsp_us += sum(p.dsp_us for p in self.prefill_sets.get(size, ()))
                self.prefill_chunks += 1
            return
        if _PLE_PREFETCH_POOL is None:
            _PLE_PREFETCH_POOL = ThreadPoolExecutor(max_workers=1)
        s0, e0, sz0, _ = plan[0]
        cur_ple = ple_table.gather_tokens(tokens[s0:e0], tokens[:s0], pad_to=sz0)
        for idx, (start, end, size, head) in enumerate(plan):
            next_fut = None
            if idx + 1 < len(plan):
                ns, ne, nsz, _ = plan[idx + 1]
                next_fut = _PLE_PREFETCH_POOL.submit(
                    ple_table.gather_tokens, tokens[ns:ne], tokens[:ns], pad_to=nsz
                )
            try:
                self.history = tokens[:start]
                self._prefill_chunk(tokens[start:end], head=head, size=size, ple_rows=cur_ple)
                self.last_prefill_dsp_us += sum(p.dsp_us for p in self.prefill_sets.get(size, ()))
                self.prefill_chunks += 1
            finally:
                if next_fut is not None:
                    cur_ple = next_fut.result()

    def prefill(self, tokens):
        """Run a whole prompt from the empty prefix (the engine's batched prefill)."""
        self._require_open()
        tokens = [int(token) for token in tokens]
        if self.length:
            self.reset()
        if any(not 0 <= token < self.vocab_size for token in tokens):
            raise ValueError("Token ID is outside the artifact vocabulary")
        if len(tokens) > self.capacity:
            raise ValueError("Context capacity exhausted; reset the conversation")
        done = 0
        plan = []
        # The largest chunks that fit; the last prompt token runs on the decode
        # parts (its logits are sampled) unless the chunks end in logits.
        keep = 0 if self.prefill_logits else 1
        sizes = list(self.prefill_sets)
        if self.prefill_padding and self.prefill_logits:
            # Whole chunks of one size, then the rest (2 or more tokens) in one chunk of the
            # smallest size that holds it, its rows after the prompt padded. Every chunk streams
            # all the weights: the plan of the least measured cost (prefill_cost) is taken, else
            # the one of the fewest chunks, then the fewest rows.
            cost = getattr(self, "prefill_cost", None) or {}
            measured = len(cost) == len(sizes)
            decode = getattr(self, "decode_cost", 0.0)
            # The exact plan (largest chunks that fit, a last token on the decode parts) competes.
            exact, left = [], len(tokens)
            for size in sizes:
                while left >= size:
                    exact.append(size)
                    left -= size
            best = ((sum(cost[size] for size in exact) + left * decode if measured else 0.0,
                     len(exact) + left, len(tokens), 1), None, 0, 0)
            for top in sizes:
                whole = len(tokens) // top
                rest = len(tokens) - whole * top
                fits = [size for size in sizes if rest <= size and rest <= 0x3ff]  # valid rows: a 10-bit field
                if rest > 1 and (not fits or whole * top + min(fits) > self.capacity):
                    continue  # a rest no padded chunk may take: the exact plan
                tail = min(fits) if rest > 1 else 0  # one last token runs on the decode parts
                last = rest == 1  # a decode step
                if measured:
                    estimate = whole * cost[top] + (cost[tail] if tail else 0.0) + (decode if last else 0.0)
                else:
                    estimate = 0.0
                key = (estimate, whole + bool(tail) + last, whole * top + tail + last, -top)
                if key < best[0]:
                    best = (key, top, whole, tail)
            if best[1] is not None:
                _, top, whole, tail = best
                for _ in range(whole):
                    plan.append((done, done + top, top, done + top >= len(tokens)))
                    done += top
                if tail:
                    plan.append((done, len(tokens), tail, True))
                    done = len(tokens)
                keep = len(tokens) - done  # (a last token is appended below)
        for chunk in sizes:
            while len(tokens) - keep - done >= chunk:
                plan.append((done, done + chunk, chunk, done + chunk >= len(tokens)))
                done += chunk
        self._run_prefill_plan(tokens, plan)
        self.length, self.history = done, tokens[:done]
        self._has_logits = bool(done) and self.prefill_logits
        for token in tokens[done:]:
            self.append(token)
