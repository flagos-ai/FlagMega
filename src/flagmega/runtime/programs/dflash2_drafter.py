# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-sequence DFlash2 block drafter for NVIDIA SM120."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
from weakref import finalize

import torch

from flagmega.runtime.hal.nvidia.async_submit import cuda_async_submit
from flagmega.runtime.programs.speculative_draft.dflash2_context import DFlash2Context
from flagmega.runtime.programs.speculative_draft.dflash2_execution import DFlash2Execution
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import _COMMIT_CHUNK
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import BASE_ROWS as BASE_ROWS
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import CAPACITY as CAPACITY
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import CONTEXT_ROWS as CONTEXT_ROWS
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import HEAD_ROWS as HEAD_ROWS
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import MASK_ID as MASK_ID
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import TAP_LAYERS as TAP_LAYERS
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import VOCAB_SIZE as VOCAB_SIZE
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import WINDOW as WINDOW
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import DFlash2DraftPrefix as DFlash2DraftPrefix
from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import DFlash2VocabMap as DFlash2VocabMap

HIDDEN = 2048

class DFlash2DrafterRuntime(DFlash2Context, DFlash2Execution):
    """Own one committed sequence, reusable workspaces, and one captured draft graph.

    Table embeddings may reside on this CUDA device or in pinned host memory.
    An embedding callback receives a one-element CUDA int32 tensor and must
    return a contiguous BF16 row on the same device using capture-safe operations.
    The caller keeps the target head table immutable while the runtime owns it.
    """

    @classmethod
    @torch.inference_mode()
    def load(
        cls, dflash2_dir, target_embed_fn_or_table, target_head_weights,
        draft_vocab_path=None, device="cuda:0", *, host_embedding=None,
    ):
        from safetensors import safe_open

        from flagmega.runtime.programs.speculative_draft.dflash2_weights import _check_config

        path = Path(dflash2_dir)
        _check_config(json.loads((path / "config.json").read_text()))
        dev = torch.device(device)
        if dev.type != "cuda" or torch.cuda.get_device_capability(dev) != (12, 0):
            raise ValueError("DFlash2 requires the nvidia-sm120 CUDA target")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if target_head_weights.shape != (VOCAB_SIZE, HIDDEN) or target_head_weights.dtype != torch.bfloat16:
            raise ValueError("target head must be a BF16 [248320, 2048] weight table")
        if target_head_weights.device.type != "cpu" and target_head_weights.device != dev:
            raise ValueError("target head table belongs to another device")
        if draft_vocab_path is None:
            draft_vocab_path = os.environ.get("FLAGMEGA_DFLASH2_VOCAB") or path / "draft_vocab.txt"
        vocab = DFlash2VocabMap.from_file(draft_vocab_path)
        runtime = cls(dev, vocab, target_embed_fn_or_table, target_head_weights, host_embedding=host_embedding)
        with torch.cuda.device(dev), safe_open(path / "model.safetensors", framework="pt", device="cpu") as weights:
            runtime._load_weights(weights)
            runtime._allocate()
            for offset in range(0, BASE_ROWS, 1024):
                tokens = vocab.base_ids[offset:offset + 1024]
                runtime._publish_rows([(i, -1, token) for i, token in enumerate(tokens, offset)])
            runtime._done.record()
        return runtime

    def __init__(self, device, vocab, embed, head, *, host_embedding=None):
        from flagmega.runtime.programs.speculative_draft.dflash2_weights import _kernels

        self.device = device
        self.vocab = vocab
        self._embed = embed
        self._host_embedding = host_embedding
        self._head = head.contiguous()
        self._conv, self._gemm, self._attn, self._selector = _kernels()
        self._projection_pdl = (os.environ.get("FLAGMEGA_DFLASH2_PDL", "1") == "1"
                                and torch.cuda.get_device_capability(device)[0] >= 9)
        self._lock = RLock()
        self._done = torch.cuda.Event()
        self._commit_stream = torch.cuda.Stream(device=device)
        self._device_index = self._commit_stream.device.index
        self._copy_driver = cuda_async_submit()
        self._capture_stream = torch.cuda.Stream(device=device)
        self._selector_stream = torch.cuda.Stream(device=device)
        self._graph = None
        self.defer_anchor_admission = host_embedding is not None
        self._commit_graph = None
        self._verify_commit = {}
        self._verify_commit_graphs = {}
        self._verify_commit_by_id = {}
        self._end = None
        self.min_pos = 0

    def _load_weights(self, source):

        def read(name, shape):
            value = source.get_tensor(name)
            if tuple(value.shape) != shape or value.dtype != torch.bfloat16:
                raise ValueError(f"unexpected DFlash2 tensor shape or dtype for {name}")
            return value

        def small(name, shape):
            return read(name, shape).to(self.device)

        self.hidden_norm = small("hidden_norm.weight", (HIDDEN,))
        self.final_norm = small("norm.weight", (HIDDEN,))
        selector = "candidate_selector."
        self.sel_h = small(selector + "hidden_projection.weight", (256, HIDDEN))
        self.all_pred = read(selector + "predecessor_codebook", (VOCAB_SIZE, 256)).pin_memory()
        self.all_succ = read(selector + "successor_codebook", (VOCAB_SIZE, 256)).pin_memory()

        def q8(weight):
            from flagmega.runtime.programs.speculative_draft.dflash2_weights import _row_int8

            codes, scales = _row_int8(weight, self.device, group=32)
            n, k = codes.shape
            # Keep each 16-row projection tile contiguous within a K panel.
            packed = codes.view(n // 16, 16, k // 256, 256).transpose(1, 2).contiguous()
            return packed.view(n, k), scales

        self.fc = q8(read("fc.weight", (HIDDEN, HIDDEN * len(TAP_LAYERS))))

        def conv_weights(weight):
            return weight.view(4, HIDDEN // 16, HIDDEN).transpose(0, 1).reshape(512, HIDDEN).to(self.device)

        layers = []
        for index in range(len(TAP_LAYERS)):
            def layer(name, shape, index=index):
                return read(f"layers.{index}.{name}", shape)

            q = layer("self_attn.q_proj.weight", (HIDDEN, HIDDEN))
            k = layer("self_attn.k_proj.weight", (256, HIDDEN))
            v = layer("self_attn.v_proj.weight", (256, HIDDEN))
            gate = layer("mlp.gate_proj.weight", (6144, HIDDEN))
            up = layer("mlp.up_proj.weight", (6144, HIDDEN))
            layers.append({
                "qkv": q8(torch.cat((q, k, v))),
                "qnorm": layer("self_attn.q_norm.weight", (128,)).to(self.device),
                "knorm": layer("self_attn.k_norm.weight", (128,)).to(self.device),
                "o": q8(layer("self_attn.o_proj.weight", (HIDDEN, HIDDEN))),
                "gate_up": q8(torch.stack((gate, up), dim=1).flatten(0, 1)),
                "down": q8(layer("mlp.down_proj.weight", (HIDDEN, 6144))),
                "attn_norm": layer("input_layernorm.weight", (HIDDEN,)).to(self.device),
                "mlp_norm": layer("post_attention_layernorm.weight", (HIDDEN,)).to(self.device),
                "attn_conv": conv_weights(layer("attention_conv.kernel_projection.weight", (512, HIDDEN))),
                "mlp_conv": conv_weights(layer("mlp_conv.kernel_projection.weight", (512, HIDDEN))),
                "attn_base": layer("attention_conv.base_kernel", (2, 2, HIDDEN)).to(self.device),
                "mlp_base": layer("mlp_conv.base_kernel", (2, 2, HIDDEN)).to(self.device),
            })
        self.layers = layers

    def _allocate(self):
        from flagmega.runtime.programs.speculative_draft.dflash2_weights import _release_commit_words

        def empty(*shape, dtype=torch.bfloat16):
            return torch.empty(shape, device=self.device, dtype=dtype)

        if self._host_embedding is None:
            self._anchor = empty(1, dtype=torch.int32)
            self._position = empty(1, dtype=torch.int32)
        else:
            words = torch.empty(2, dtype=torch.int32, device="cpu", pin_memory=True)
            self._draft_words = words.numpy()
            self._draft_word_address = words.data_ptr()
            self._anchor, self._position = words[:1], words[1:]
        self._bounds = torch.zeros(2, device=self.device, dtype=torch.int32)
        self._draft_host = torch.empty(7, dtype=torch.int32, device="cpu", pin_memory=True)
        self._draft_conf = torch.empty(7, dtype=torch.float32, device="cpu", pin_memory=True)
        self._out = self._draft_host if self._host_embedding is not None else empty(7, dtype=torch.int32)
        self._draft_visible = torch.cuda.Event()
        if self._host_embedding is not None:
            finalize(self, _release_commit_words, self._draft_visible, words).atexit = False
        self.tokens = torch.full((HEAD_ROWS,), -1, device=self.device, dtype=torch.int32)
        self.col_of = torch.full((VOCAB_SIZE,), -1, device=self.device, dtype=torch.int32)
        self.head_codes = torch.zeros((HEAD_ROWS, HIDDEN), device=self.device, dtype=torch.int8)
        self.head_scale = torch.zeros(HEAD_ROWS, device=self.device, dtype=torch.float32)
        self._context_head_pin = None
        if self._head.device.type == "cpu":
            self._context_head_pin = torch.empty(HIDDEN, dtype=torch.bfloat16, pin_memory=True)
            self._context_head_ready = torch.cuda.Event()
            finalize(self, _release_commit_words, self._context_head_ready, self._context_head_pin).atexit = False
        self.pred = empty(BASE_ROWS + CONTEXT_ROWS, 256)
        self.succ = torch.empty_like(self.pred)
        self.freq = 1e7 ** (-torch.arange(64, device=self.device, dtype=torch.float32) / 64)
        # FP16 keeps the 16-bit cache footprint and reduces rounding drift in later draft positions.
        self.keys = empty(len(TAP_LAYERS), CAPACITY, 2, 128, dtype=torch.float16)
        self.values = torch.empty_like(self.keys)
        self._commit_taps = empty(8, HIDDEN * len(TAP_LAYERS))
        self._commit_position = empty(1, dtype=torch.int32)
        self._commit_minimum = empty(1, dtype=torch.int32)
        self._commit_hidden = empty(_COMMIT_CHUNK, HIDDEN, dtype=torch.float32)
        self._commit_norm = empty(_COMMIT_CHUNK, HIDDEN, dtype=torch.float32)
        self._commit_kv = empty(_COMMIT_CHUNK, 512, dtype=torch.float32)
        self._residual = empty(8, HIDDEN, dtype=torch.float32)
        self._norm = torch.empty_like(self._residual)
        self._act = empty(8, HIDDEN, dtype=torch.float32)
        self._dyn = empty(8, 512, dtype=torch.float32)
        self._qkv = empty(8, 2560, dtype=torch.float32)
        self._query = empty(8, HIDDEN, dtype=torch.float32)
        self._draft_keys = empty(8, 2, 128, dtype=torch.float32)
        self._draft_values = torch.empty_like(self._draft_keys)
        self._att = empty(8, HIDDEN, dtype=torch.float32)
        self._partial = empty(128, 17, 128, dtype=torch.float32)
        self._stats = empty(128, 2, 17, dtype=torch.float32)
        self._proj = torch.empty_like(self._residual)
        self._glu = empty(8, 6144, dtype=torch.float32)
        self._head_planes = empty(16, HIDDEN, dtype=torch.float16)
        self._scales = empty(7, dtype=torch.float32)
        self.hidden = empty(7, HIDDEN, dtype=torch.float32)
        self.sel_hidden = empty(7, 256, dtype=torch.float32)
        self.candidates = empty(7, 16, dtype=torch.int32)
        self.logits = empty(7, 16, dtype=torch.float32)
        self._topk = empty(7, HEAD_ROWS // 128, 16, dtype=torch.int64)

        if self._host_embedding is not None:
            self._mask = self._host_embedding([MASK_ID]).reshape(HIDDEN).to(self.device)
            self._embed_row = empty(1, HIDDEN)
            self._embed_pin = torch.empty((1, HIDDEN), dtype=torch.bfloat16, pin_memory=True)
            self._embed_bytes = memoryview(self._embed_pin.view(torch.uint8).numpy()).cast("B")
            self._embed_dma = torch.cuda.Event()
            self._embedding_stream = torch.cuda.Stream(device=self.device)
            self._embed_addresses = self._embed_row.data_ptr(), self._embed_pin.data_ptr(), self._embed_pin.nbytes
            self._embed_dma.record(self._embedding_stream)
            finalize(self, _release_commit_words, self._embed_dma, (self._embed_pin, self._embed_row)).atexit = False
            self._staged_anchor = None
        elif callable(self._embed):
            mask = torch.tensor([MASK_ID], device=self.device, dtype=torch.int32)
            self._mask = self._embed(mask).reshape(HIDDEN).contiguous()
            if self._mask.dtype != torch.bfloat16 or self._mask.device != self.device:
                raise ValueError("embedding callback must return BF16 rows on the drafter's device")
        else:
            if self._embed.shape != (VOCAB_SIZE, HIDDEN) or self._embed.dtype != torch.bfloat16:
                raise ValueError("target embeddings must be a BF16 [248320, 2048] table")
            self._embed = self._embed.contiguous()
            if self._embed.device.type == "cpu" and not self._embed.is_pinned():
                self._embed = self._embed.pin_memory()
            if self._embed.device.type != "cpu" and self._embed.device != self.device:
                raise ValueError("target embedding table belongs to another device")
            self._mask = self._embed[MASK_ID].to(self.device)

    def _publish_rows(self, changes):
        from flagmega.runtime.programs.speculative_draft.dflash2_weights import _row_int8

        if not changes:
            return
        slots, old, tokens = zip(*changes, strict=True)
        index = torch.tensor(slots, device=self.device)
        host = torch.tensor(tokens)
        device_tokens = host.to(self.device)
        source = self._head.index_select(0, host.to(self._head.device)).to(self.device)
        codes, scales = _row_int8(source, self.device)
        pred = self.all_pred.index_select(0, host).to(self.device)
        succ = self.all_succ.index_select(0, host).to(self.device)
        evicted = torch.tensor([token for token in old if token >= 0], device=self.device, dtype=torch.int64)
        token_ids = device_tokens.to(torch.int32)
        columns = index.to(torch.int32)
        self.col_of.index_fill_(0, evicted, -1)
        tiles = self.head_codes.view(HEAD_ROWS // 16, HIDDEN // 256, 16, 256)
        tiles[index // 16, :, index % 16, :] = codes.view(len(slots), HIDDEN // 256, 256)
        self.head_scale.index_copy_(0, index, scales.flatten())
        self.pred.index_copy_(0, index, pred)
        self.succ.index_copy_(0, index, succ)
        self.tokens.index_copy_(0, index, token_ids)
        self.col_of.index_copy_(0, device_tokens, columns)

    def _stream(self, stream):
        if stream is None:
            return torch.cuda.current_stream(self.device)
        if stream.device != self.device:
            raise ValueError("CUDA stream belongs to another device")
        return stream
