# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Manage retained draft context, prefix snapshots and verification commits."""

from __future__ import annotations

from weakref import finalize

import torch

from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import (
    _COMMIT_CHUNK,
    BASE_ROWS,
    CAPACITY,
    TAP_LAYERS,
    WINDOW,
    DFlash2DraftPrefix,
)


class DFlash2Context:
    """Manage retained draft context, prefix snapshots and verification commits."""

    def _publish_context(self, changes):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        try:
            if len(changes) == 1:
                (column, old, token), = changes
                source = self._head[token]
                if self._context_head_pin is not None:
                    self._context_head_ready.synchronize()
                    self._context_head_pin.copy_(source)
                    source = self._context_head_pin
                self._selector.publish_context_row[(1,)](
                    source, self.all_pred, self.all_succ, self.head_codes, self.head_scale,
                    self.pred, self.succ, self.tokens, self.col_of, column, old, token, HIDDEN, 256,
                    num_warps=4, enable_fp_fusion=False,
                )
                if self._context_head_pin is not None:
                    self._context_head_ready.record()
            else:
                self._publish_rows(changes)
        except Exception:
            self.vocab._rollback(changes)
            raise

    @torch.inference_mode()
    def note_prompt(self, ids, *, stream=None):
        """Admit the latest unlisted prompt tokens and upload their rows."""
        active = self._stream(stream)
        with self._lock:
            changes = self.vocab.note_prompt(ids)
            if changes:
                with torch.cuda.stream(active):
                    self._done.wait()
                    self._publish_context(changes)
                    self._done.record()

    @torch.inference_mode()
    def note_token(self, token: int, *, stream=None):
        """Admit one recent token and upload its head and selector rows."""
        with self._lock:
            self.vocab._validate(token)
            if token in self.vocab._base or token in self.vocab._context:
                return
            with torch.cuda.stream(self._stream(stream)):
                self._done.wait()
                change = self.vocab.note_token(token)
                self._publish_context([change])
                self._done.record()

    @torch.inference_mode()
    def reset(self):
        """Clear committed coverage and dynamic vocabulary while preserving graph addresses."""
        with self._lock, torch.cuda.device(self.device):
            self._done.wait()
            stale = [token for token in self.vocab.ids[BASE_ROWS:] if token >= 0]
            if stale:
                self.col_of[torch.tensor(stale, device=self.device)] = -1
            self.tokens[BASE_ROWS:].fill_(-1)
            self._bounds.zero_()
            self.vocab.reset()
            self.min_pos = 0
            self._end = None
            self._done.record()

    @torch.inference_mode()
    def snapshot_prefix(self):
        with self._lock, torch.cuda.device(self.device):
            self._done.synchronize()
            return DFlash2DraftPrefix(
                self.keys.to("cpu", copy=True), self.values.to("cpu", copy=True), self._bounds.to("cpu", copy=True),
                tuple(buffer.to("cpu", copy=True) for buffer in self._prefix_selector_buffers()),
                self.min_pos, self._end, tuple(self.vocab._ring), self.vocab._next,
            )

    def _prefix_selector_buffers(self):
        base_rows = len(self.vocab.base_ids)
        dynamic = slice(base_rows, base_rows + self.vocab.context_slots)
        # The packed codes use complete 16-row tiles; the dynamic region is tile-aligned.
        return (
            self.head_codes[dynamic], self.head_scale[dynamic], self.pred[dynamic], self.succ[dynamic],
            self.tokens[dynamic], self.col_of,
        )

    @torch.inference_mode()
    def restore_prefix(self, prefix):
        with self._lock, torch.cuda.device(self.device):
            self._done.wait()
            self.keys.copy_(prefix.keys)
            self.values.copy_(prefix.values)
            self._bounds.copy_(prefix.bounds)
            for buffer, saved in zip(self._prefix_selector_buffers(), prefix.selector, strict=True):
                buffer.copy_(saved)
            self.min_pos, self._end = prefix.minimum, prefix.end
            self.vocab._ring[:] = prefix.vocabulary
            self.vocab._next = prefix.next_slot
            self.vocab._context = {token for token in prefix.vocabulary if token >= 0}
            self._done.record()

    def _commit_rows(self, taps, start_pos, tile, *, device_position=False):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        t = taps.shape[0]
        hidden = self._commit_hidden[:t]
        norm = self._commit_norm[:t]
        kv = self._commit_kv[:t]
        if t <= 8:
            self._q8(taps, self.fc, hidden)
        else:
            self._mma(taps, self.fc[0], hidden, scales=self.fc[1], tile=tile, packed=True)
        self._conv.rmsnorm_bf16[(t,)](hidden, self.hidden_norm, norm, HIDDEN)
        for i, layer in enumerate(self.layers):
            code, scale = layer["qkv"]
            weights = code[HIDDEN:], scale[HIDDEN:]
            if t <= 8:
                self._q8(norm, weights, kv)
            else:
                self._mma(norm, weights[0], kv, scales=weights[1], tile=tile, wide=True, packed=True)
            self._attn.qk_norm_rope_ring_write[(t, 2)](
                kv, layer["qnorm"], layer["knorm"], self.freq, start_pos, self._query,
                self.keys[i], self.values[i], CAPACITY, 16, 2, 128, True,
                DEVICE_POSITION=device_position, num_warps=2, enable_fp_fusion=False,
            )

    def _commit_pass(self, taps, start_pos, min_pos, *, graph_stream=None):
        t = taps.shape[0]
        tile = (16, 32, 32) if t <= 16 else (32, 64, 32)
        if graph_stream is not None:
            binding = self._verify_commit.get(t)
            if binding is not None and taps is binding[0]:
                self._replay_verify_commit(binding, start_pos, min_pos, tile, graph_stream)
                return
        if graph_stream is not None and t == 8 and taps.dtype == self._commit_taps.dtype:
            self._commit_taps.copy_(taps)
            self._commit_position.fill_(start_pos)
            self._commit_minimum.fill_(min_pos)
            if self._commit_graph is None:
                def commit_fixed():
                    self._commit_rows(self._commit_taps, self._commit_position, tile, device_position=True)
                    self._bounds[:1].copy_(self._commit_minimum)
                    torch.add(self._commit_position, t, out=self._bounds[1:])

                capture = self._capture_stream
                capture.wait_stream(graph_stream)
                with torch.cuda.stream(capture):
                    commit_fixed()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=capture, capture_error_mode="thread_local"):
                        commit_fixed()
                graph_stream.wait_stream(capture)
                self._commit_graph = graph
            self._commit_graph.replay()
            return
        for offset in range(0, t, _COMMIT_CHUNK):
            self._commit_rows(taps[offset:offset + _COMMIT_CHUNK], start_pos + offset, tile)
        self._bounds[:1].fill_(min_pos)
        self._bounds[1:].fill_(start_pos + t)

    def bind_verify_taps(self, taps):
        """Bind the session's stable BF16 tap output directly to the commit graph."""
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN
        from flagmega.runtime.programs.speculative_draft.dflash2_weights import _release_commit_words

        if (taps.ndim != 2 or not 1 <= taps.shape[0] <= 8 or taps.shape[1] != HIDDEN * len(TAP_LAYERS)
                or taps.device != self.device
                or taps.dtype != torch.bfloat16 or not taps.is_contiguous()):
            raise ValueError("expected a contiguous BF16 CUDA tap output with one to eight rows")
        if taps.shape[0] in self._verify_commit:
            raise ValueError("verify taps are already bound for this width")
        words = torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True)
        done = torch.cuda.Event()
        finalize(self, _release_commit_words, done, words).atexit = False
        binding = taps, words, words.numpy(), done
        width = taps.shape[0]
        self._verify_commit[width] = binding
        self._verify_commit_by_id[id(taps)] = width, binding

    def _replay_verify_commit(self, binding, start_pos, min_pos, tile, stream):
        taps, words, host_words, done = binding
        t = taps.shape[0]
        if not done.query():
            done.synchronize()
        host_words[:] = start_pos, min_pos
        graph = self._verify_commit_graphs.get(t)
        if graph is None:
            def commit_fixed():
                self._commit_rows(taps, words, tile, device_position=True)
                self._attn.commit_bounds[(1,)](words, self._bounds, t, num_warps=1)

            capture = self._capture_stream
            capture.wait_stream(stream)
            with torch.cuda.stream(capture):
                commit_fixed()
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=capture, capture_error_mode="thread_local"):
                    commit_fixed()
                graph = cuda_async_submit().instantiate(graph)
            stream.wait_stream(capture)
            self._verify_commit_graphs[t] = graph
        graph.launch(stream.cuda_stream)
        done.record(stream)

    @torch.inference_mode()
    def commit_taps(self, taps_bf16_or_fp32: torch.Tensor, start_pos: int, *, stream=None):
        """Commit consecutive tap rows. Overwriting a retained prefix truncates its suffix."""
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        taps = taps_bf16_or_fp32
        if (taps.ndim != 2 or taps.shape[1] != HIDDEN * len(TAP_LAYERS)
                or not 1 <= taps.shape[0] <= WINDOW or taps.device != self.device
                or taps.dtype not in (torch.bfloat16, torch.float32)):
            raise ValueError("expected [T, 10240] BF16/FP32 CUDA taps with 1 <= T <= 2048")
        if not isinstance(start_pos, int) or not 0 <= start_pos < 2**31 - taps.shape[0] - 8:
            raise ValueError("commit position outside the int32 domain")
        end = start_pos + taps.shape[0]
        with self._lock, torch.cuda.stream(self._stream(stream)):
            if self._end is not None and not self.min_pos <= start_pos <= self._end:
                raise ValueError("commit must append to or replace retained context")
            first = start_pos if self._end is None else self.min_pos
            minimum = max(first, end - CAPACITY)
            self._done.wait()
            active = torch.cuda.current_stream(self.device)
            capture_stream = None if torch.cuda.is_current_stream_capturing() else active
            self._commit_pass(taps.contiguous(), start_pos, minimum, graph_stream=capture_stream)
            taps.record_stream(active)
            self.min_pos = minimum
            self._end = end
            self._done.record()

    @torch.inference_mode()
    def commit_after(self, event, taps_bf16_or_fp32: torch.Tensor, start_pos: int, *, stream=None):
        """Queue a tap commit behind a producer event on the dedicated commit stream."""
        commit_stream = self._commit_stream if stream is None else self._stream(stream)
        bound = self._verify_commit_by_id.get(id(taps_bf16_or_fp32))
        if (bound is not None and stream is None and isinstance(start_pos, int)
                and 0 <= start_pos < 2**31 - bound[0] - 8
                and torch.cuda.current_device() == self._device_index):
            width, (_, _, host_words, done) = bound
            graph = self._verify_commit_graphs.get(width)
            if graph is not None:
                with self._lock:
                    if self._end is not None and not self.min_pos <= start_pos <= self._end:
                        raise ValueError("commit must append to or replace retained context")
                    end = start_pos + width
                    minimum = max(start_pos if self._end is None else self.min_pos, end - CAPACITY)
                    if not done.query():
                        done.synchronize()
                    host_words[:] = start_pos, minimum
                    active = commit_stream.cuda_stream
                    driver = self._copy_driver
                    producer, previous = event.cuda_event, self._done.cuda_event
                    done_handle = done.cuda_event
                    if producer:
                        driver.check(driver.cuStreamWaitEvent(active, producer, 0))
                    if previous:
                        driver.check(driver.cuStreamWaitEvent(active, previous, 0))
                    graph.launch(active)
                    driver.check(driver.cuEventRecord(done_handle, active))
                    driver.check(driver.cuEventRecord(previous, active))
                    self.min_pos, self._end = minimum, end
                return
        commit_stream.wait_event(event)
        self.commit_taps(taps_bf16_or_fp32, start_pos, stream=commit_stream)
