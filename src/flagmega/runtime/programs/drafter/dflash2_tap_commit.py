# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence DFlash2 block drafter for NVIDIA SM120."""

from __future__ import annotations

from math import gcd
from weakref import finalize

import torch

from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit
from flagmega.runtime.programs.drafter.dflash2_geometry import (
    _COMMIT_CHUNK,
    CAPACITY,
    HIDDEN,
    TAP_LAYERS,
    WINDOW,
)


class DrafterTapCommit:
    def _mma(self, x, weight, out, *, scales=None, tile=(16, 32, 32), wide=False, packed=False):
        m, k = x.shape
        n = weight.shape[0]
        bm, bn, bk = tile
        group = 0 if scales is None else k // scales.shape[1]
        self._gemm.gemm_mma[((m + bm - 1) // bm, (n + bn - 1) // bn)](
            x, weight, scales, out, m, n, k, bm, bn, bk, group, wide, packed,
        )

    def _bf16_m8(self, x, weight, out, *, base=None):
        m, k = x.shape
        n = weight.shape[0]
        options = {"PDL": True, "launch_pdl": True} if getattr(self, "_projection_pdl", False) else {}
        self._gemm.gemm_bf16_m8[((n + 15) // 16,)](
            x, weight, out, base, self._act, m, n, k, 16, 128, base is not None,
            num_warps=2, num_stages=3, enable_fp_fusion=False, **options,
        )

    def _q8(self, x, weight, out, *, swiglu=False):
        code, scale = weight
        m, k = x.shape
        n = code.shape[0]
        wide = x.dtype == torch.float32
        options = {"PDL": True, "launch_pdl": True} if getattr(self, "_projection_pdl", False) else {}
        if swiglu or (wide and 2 * n <= k < 4 * n):
            tile, split, warps, stages, registers = 16, 16, 4, 1, None
        elif 4 * n <= k and n <= 32 * 16:
            tile, split, warps, stages, registers = 8, 8, 2, 3, 128
        elif not wide and k >= 2 * n:
            tile, split, warps, stages, registers = 32, 8, 4, 3, 128
        elif n == k and wide:
            tile, split, warps, stages, registers = 32, 8, 4, 2, 128
        else:
            tile, split, warps, stages, registers = 16, 8, 2, 2, 128
            if wide and n > k:
                options["WEIGHT_EVICTION"] = ""
        split = gcd(split, k // 32)
        self._gemm.gemm_m8[((n + tile - 1) // tile,)](
            x, code, scale, out, m, n, k, tile, split, swiglu, num_warps=warps, num_stages=stages,
            maxnreg=registers, **options,
        )

    def _commit_rows(self, taps, start_pos, tile, *, device_position=False):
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
        from flagmega.runtime.programs.dflash2_drafter import _release_commit_words

        """Bind the session's stable BF16 tap output directly to the commit graph."""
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
                    if self._native_submit is not None:
                        driver.check(self._native_submit.dflash_commit_submit(
                            active, producer, previous, graph.handle, done_handle, previous,
                        ))
                    else:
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
