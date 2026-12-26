# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Launch DFlash2 draft operations and stage anchor embeddings."""

from __future__ import annotations

from math import gcd

import torch


class DFlash2Execution:
    """Launch DFlash2 draft operations and stage anchor embeddings."""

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

    def _convolution_input(self, layer, side, *, normalized=False):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        if not normalized:
            self._conv.rmsnorm_bf16[(8,)](self._residual, layer[f"{side}_norm"], self._norm, HIDDEN)
        self._bf16_m8(self._norm, layer[f"{side}_conv"], self._dyn, base=layer[f"{side}_base"])

    def _convolution_output(self, base):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        self._conv.dyn_conv2_add[(8, 8)](
            self._proj, self._dyn, base, self._residual, HIDDEN, 16, 256,
            enable_fp_fusion=False,
        )

    def _convolution_output_norm(self, base, norm, out, *, skip_anchor=False):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        self._conv.dyn_conv2_add_norm[(8,)](
            self._proj, self._dyn, base, self._residual, norm, out, self._head_planes, self._scales,
            HIDDEN, 16, skip_anchor, num_warps=8, enable_fp_fusion=False,
        )

    def _draft_pass(self, anchor, pos, out, confidence=None):
        from flagmega.runtime.programs.dflash2_drafter import HIDDEN

        gathered = self._host_embedding is not None or callable(self._embed)
        if self._host_embedding is not None:
            table = self._embed_row
        else:
            table = self._embed(anchor) if gathered else self._embed
        self._conv.embed_block[(8,)](
            table, self._mask, anchor, self._residual, self.layers[0]["attn_norm"], self._norm, HIDDEN, gathered,
        )
        for i, layer in enumerate(self.layers):
            self._convolution_input(layer, "attn", normalized=True)
            self._q8(self._act, layer["qkv"], self._qkv)
            self._attn.qk_norm_rope_ring_write[(8, 18)](
                self._qkv, layer["qnorm"], layer["knorm"], self.freq, pos, self._query,
                self._draft_keys, self._draft_values, 8, 16, 2, 128, False,
                num_warps=1, enable_fp_fusion=False,
            )
            self._attn.swa_gqa_attn_b8(
                self._query, self.keys[i], self.values[i], self._draft_keys, self._draft_values,
                pos, self._bounds, self._partial, self._stats, self._att,
            )
            self._q8(self._att, layer["o"], self._proj)
            self._convolution_output_norm(layer["attn_base"], layer["mlp_norm"], self._norm)
            self._convolution_input(layer, "mlp", normalized=True)
            self._q8(self._act, layer["gate_up"], self._glu, swiglu=True)
            self._q8(self._glu, layer["down"], self._proj)
            if i + 1 < len(self.layers):
                self._convolution_output_norm(layer["mlp_base"], self.layers[i + 1]["attn_norm"], self._norm)
            else:
                self._convolution_output_norm(layer["mlp_base"], self.final_norm, self.hidden, skip_anchor=True)

        stream = torch.cuda.current_stream(self.device)
        self._selector_stream.wait_stream(stream)
        with torch.cuda.stream(self._selector_stream):
            self._bf16_m8(self.hidden, self.sel_h, self.sel_hidden)
        self._selector.draft_vocab_head_topk16(
            self.head_codes, self.head_scale, self.tokens,
            self._head_planes, self._scales, self._topk, self.candidates, self.logits,
        )
        stream.wait_stream(self._selector_stream)
        self._selector.candidate_selector_walk[(1,)](
            anchor, self.candidates, self.logits, self.sel_hidden, self.col_of,
            self.pred, self.succ, self.all_pred, self.all_succ, out, confidence,
        )

    def _capture(self, stream):
        self._capture_stream.wait_stream(stream)
        with torch.cuda.stream(self._capture_stream):
            self._draft_pass(self._anchor, self._position, self._out, self._draft_conf)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=self._capture_stream, capture_error_mode="thread_local"):
                self._draft_pass(self._anchor, self._position, self._out, self._draft_conf)
        stream.wait_stream(self._capture_stream)
        self._graph = graph

    @torch.inference_mode()
    def draft_device(self, anchor_dev_i32, pos_dev_i32, out_draft_dev_i32, *, stream=None):
        """Replay the captured draft with device I/O.

        The token and position scalars must be in range, and the position must
        immediately follow context or name a retained position. For external
        capture, warm up first and order graph replays with commits on the caller's
        stream. Call note_token before drafting to admit an out-of-base anchor.
        """
        if self._host_embedding is not None:
            raise ValueError("Host-backed embeddings require a host-visible anchor via draft().")
        for tensor, size in ((anchor_dev_i32, 1), (pos_dev_i32, 1), (out_draft_dev_i32, 7)):
            if (tensor.dtype != torch.int32 or tensor.device != self.device
                    or tensor.numel() != size or not tensor.is_contiguous()):
                raise ValueError("draft_device requires contiguous int32 tensors on the runtime device")
        active = self._stream(stream)
        with self._lock, torch.cuda.stream(active):
            if torch.cuda.is_current_stream_capturing():
                if self._graph is None:
                    raise RuntimeError("warm up draft_device before external graph capture")
                self._draft_pass(anchor_dev_i32, pos_dev_i32, out_draft_dev_i32)
                return
            self._done.wait()
            self._anchor.copy_(anchor_dev_i32.reshape(1), non_blocking=True)
            self._position.copy_(pos_dev_i32.reshape(1), non_blocking=True)
            if self._graph is None:
                self._capture(active)
            self._graph.replay()
            out_draft_dev_i32.view(7).copy_(self._out, non_blocking=True)
            self._done.record()

    @torch.inference_mode()
    def stage_anchor(self, token, gather_into=None, *, gather_row_into=None):
        """Stage the accepted anchor while the target commits its own state."""
        if self._host_embedding is None:
            return
        with self._lock:
            source = self._embed_pin
            if not self._embed_dma.query():
                source = torch.empty_like(source, pin_memory=True)
            if gather_row_into is not None:
                destination = (self._embed_bytes if source is self._embed_pin
                               else memoryview(source.view(torch.uint8).numpy()).cast("B"))
                gather_row_into(token, destination)
            elif gather_into is not None:
                gather_into([token], out=source)
            else:
                source.copy_(self._host_embedding([token]))
            # A reentrant on_queued callback can stage the next anchor before
            # the current draft has finished reading this row.
            stream = self._embedding_stream
            if source is self._embed_pin and torch.cuda.current_device() == self._device_index:
                driver = self._copy_driver
                active = stream.cuda_stream
                after = None if self._draft_visible.query() else self._draft_visible.cuda_event
                ready = self._embed_dma.cuda_event
                if after:
                    driver.check(driver.cuStreamWaitEvent(active, after, 0))
                driver.check(driver.cuMemcpyHtoDAsync_v2(*self._embed_addresses, active))
                driver.check(driver.cuEventRecord(ready, active))
            else:
                with torch.cuda.stream(stream):
                    if not self._draft_visible.query():
                        stream.wait_event(self._draft_visible)
                    self._embed_row.copy_(source, non_blocking=True)
                    self._embed_dma.record(stream)
            self._staged_anchor = token

    @torch.inference_mode()
    def draft(self, anchor_token_id: int, pos: int, *, stream=None, on_queued=None, defer_anchor=False) -> list[int]:
        """Return seven greedy token IDs and admit the anchor into the vocabulary."""
        ids, _ = self._draft(anchor_token_id, pos, stream, on_queued, defer_anchor, with_confidence=False)
        return ids

    @torch.inference_mode()
    def draft_with_confidence(self, anchor_token_id: int, pos: int, *, stream=None, on_queued=None,
                              defer_anchor=False):
        """Return seven greedy token IDs and their top-16 selector probabilities."""
        return self._draft(anchor_token_id, pos, stream, on_queued, defer_anchor, with_confidence=True)

    def _draft(self, anchor_token_id, pos, stream, on_queued, defer_anchor, *, with_confidence):
        if not isinstance(pos, int) or not 0 <= pos < 2**31 - 8:
            raise ValueError("draft position outside the int32 domain")
        active = self._stream(stream)
        with self._lock:
            if self._end is not None and not self.min_pos <= pos <= self._end:
                raise ValueError("draft position is outside the committed context")
            if defer_anchor:
                self.vocab._validate(anchor_token_id)
            else:
                self.note_token(anchor_token_id, stream=active)
            self._queue_draft(anchor_token_id, pos, active)
            try:
                if on_queued is not None:
                    on_queued()
                if defer_anchor:
                    self.note_token(anchor_token_id, stream=active)
            finally:
                # A callback can fail. Wait before releasing the pinned input and output rows.
                self._draft_visible.synchronize()
            return self._draft_host.tolist(), self._draft_conf.tolist() if with_confidence else None

    def _queue_draft(self, anchor, position, active):
        with torch.cuda.stream(active):
            self._done.wait()
            if self._host_embedding is not None:
                if self._staged_anchor != anchor:
                    self.stage_anchor(anchor)
                active.wait_event(self._embed_dma)
                self._staged_anchor = None
                self._draft_words[:] = anchor, position
            else:
                self._anchor.fill_(anchor)
                self._position.fill_(position)
            if self._graph is None:
                self._capture(active)
            self._graph.replay()
            if self._out is not self._draft_host:
                self._draft_host.copy_(self._out, non_blocking=True)
            self._draft_visible.record()
            self._done.record()
