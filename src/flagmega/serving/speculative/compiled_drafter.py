# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device- and model-agnostic DFlash2 drafter backed by compiled FlagMega artifacts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any

import torch

from flagmega.artifacts.speculative import is_compiled_dflash2_artifact as is_compiled_dflash2_artifact
from flagmega.errors import RuntimeContractError
from flagmega.runtime.hal import device_hal_for_device, device_namespace
from flagmega.serving.speculative.vocab_map import VocabShortlist, candidate_selector_walk_torch


@dataclass(frozen=True)
class CompiledDrafterConfig:
    """Self-describing drafter geometry parsed from compiled artifact metadata."""

    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    num_key_value_heads: int
    head_dim: int
    sliding_window: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int = 0
    selector_rank: int = 0
    selector_top_k: int = 16

    @property
    def tap_width(self) -> int:
        return self.hidden_size * len(self.target_layer_ids)

    @classmethod
    def from_source(cls, source: CompiledDrafterConfig | Mapping[str, Any] | Any) -> CompiledDrafterConfig:
        if isinstance(source, cls):
            return source
        if isinstance(source, Mapping):
            layers = source.get("target_layer_ids")
            if not layers:
                raise RuntimeContractError("Compiled DFlash2 metadata is missing 'target_layer_ids'.")
            return cls(
                hidden_size=int(source["hidden_size"]),
                vocab_size=int(source["vocab_size"]),
                num_hidden_layers=int(source["num_hidden_layers"]),
                num_key_value_heads=int(source["num_key_value_heads"]),
                head_dim=int(source["head_dim"]),
                sliding_window=int(source["sliding_window"]),
                block_size=int(source["block_size"]),
                target_layer_ids=tuple(int(layer) for layer in layers),
                mask_token_id=int(source.get("mask_token_id", 0)),
                selector_rank=int(source.get("selector_rank", 0)),
                selector_top_k=int(source.get("selector_top_k", 16) or 16),
            )
        if hasattr(source, "to_metadata"):
            return cls.from_source(source.to_metadata())
        raise RuntimeContractError(f"Unsupported DFlash2 drafter config source: {type(source).__name__}.")


def _config_from_module(module: Any) -> CompiledDrafterConfig:
    meta = getattr(module, "metadata", {}) or {}
    raw = meta.get("dflash2_config")
    if not isinstance(raw, Mapping):
        raise RuntimeContractError("Compiled DFlash2 artifact is missing 'dflash2_config' metadata.")
    return CompiledDrafterConfig.from_source(raw)


class CompiledDFlash2DrafterRuntime:
    """Generic DFlash2 drafter executing compiled FlagMega ``commit`` & ``draft`` artifacts.

    Contains zero hardcoded model dimensions or vendor/GPU assumptions. All geometry
    comes from compiled artifact metadata, optional vocabulary shortlist + autoregressive
    candidate selector run portably across CPU/GPU, and streams/events go through ``DeviceHal``.
    """

    def __init__(
        self,
        config: CompiledDrafterConfig | Mapping[str, Any] | Any,
        *,
        commit_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]],
        draft_fn: Callable[..., tuple[torch.Tensor, ...] | torch.Tensor],
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        head_weights: torch.Tensor,
        device: str | torch.device = "cpu",
        vocab_map: VocabShortlist | None = None,
        selector_pred: torch.Tensor | None = None,
        selector_succ: torch.Tensor | None = None,
    ) -> None:
        self.config = CompiledDrafterConfig.from_source(config)
        self.device = torch.device(device)
        self._hal = device_hal_for_device(torch, self.device)
        self._commit_fn = commit_fn
        self._draft_fn = draft_fn
        self._embed_fn = embed_fn
        self.vocab = vocab_map
        self._head_cpu = head_weights.contiguous()
        if tuple(self._head_cpu.shape) != (self.config.vocab_size, self.config.hidden_size):
            raise RuntimeContractError(
                f"Target head must have shape ({self.config.vocab_size}, {self.config.hidden_size}), "
                f"got {tuple(self._head_cpu.shape)}."
            )
        self._head_dev: torch.Tensor | None = None
        self._shortlist_head: torch.Tensor | None = None
        self._shortlist_ids: torch.Tensor | None = None
        if self.vocab is None:
            self._head_dev = self._head_cpu.to(device=self.device, dtype=torch.bfloat16).contiguous()
        else:
            self._init_shortlist_buffers()

        self._selector_pred = (
            None if selector_pred is None else selector_pred.to(device=self.device, dtype=torch.bfloat16).contiguous()
        )
        self._selector_succ = (
            None if selector_succ is None else selector_succ.to(device=self.device, dtype=torch.bfloat16).contiguous()
        )
        self._lock = RLock()
        self._done = self._hal.create_event()
        self._commit_stream = self._hal.create_stream(self.device)
        self._k_ring = torch.zeros(
            (
                self.config.num_hidden_layers,
                self.config.sliding_window,
                self.config.num_key_value_heads,
                self.config.head_dim,
            ),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self._v_ring = torch.zeros_like(self._k_ring)
        self._mask_embed = self._lookup_embeddings([self.config.mask_token_id])[0]
        self._end: int | None = None
        self.min_pos = 0
        self.defer_anchor_admission = False

    def _init_shortlist_buffers(self) -> None:
        assert self.vocab is not None
        rows = self.vocab.head_rows
        self._shortlist_head = torch.zeros(
            (rows, self.config.hidden_size), dtype=torch.bfloat16, device=self.device,
        )
        self._shortlist_ids = torch.full((rows,), -1, dtype=torch.int32, device=self.device)
        base_idx = torch.tensor(self.vocab.base_ids, dtype=torch.int64, device=self._head_cpu.device)
        self._shortlist_head[:self.vocab.base_rows].copy_(
            self._head_cpu.index_select(0, base_idx).to(device=self.device, dtype=torch.bfloat16),
        )
        self._shortlist_ids[:self.vocab.base_rows].copy_(
            torch.tensor(self.vocab.base_ids, dtype=torch.int32, device=self.device),
        )

    def _apply_shortlist_updates(self, updates: list[tuple[int, int, int]]) -> None:
        if not updates or self._shortlist_head is None or self._shortlist_ids is None:
            return
        for slot, _old, token in updates:
            if token < 0:
                self._shortlist_ids[slot] = -1
            else:
                self._shortlist_head[slot].copy_(
                    self._head_cpu[token].to(device=self.device, dtype=torch.bfloat16),
                )
                self._shortlist_ids[slot] = token

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def tap_layers(self) -> tuple[int, ...]:
        return self.config.target_layer_ids

    @property
    def tap_width(self) -> int:
        return self.config.tap_width

    @property
    def window(self) -> int:
        return self.config.sliding_window

    @property
    def block_size(self) -> int:
        return self.config.block_size

    @classmethod
    def load(
        cls,
        artifact_dir: str | Path,
        target_embed_fn_or_table: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None,
        target_head_weights: torch.Tensor,
        *,
        draft_vocab_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        host_embedding: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> CompiledDFlash2DrafterRuntime:
        """Load compiled ``commit/`` and ``draft/`` FlagMega artifacts from ``artifact_dir``."""
        from flagmega.runtime import load as load_artifact

        root = Path(artifact_dir)
        if not is_compiled_dflash2_artifact(root):
            raise RuntimeContractError(
                f"Expected compiled DFlash2 artifact directories 'commit/' and 'draft/' under {root}."
            )
        dev = torch.device(device)
        commit_rt = load_artifact(root / "commit", device=dev)
        draft_rt = load_artifact(root / "draft", device=dev)
        config = _config_from_module(draft_rt.ir_module)
        commit_config = _config_from_module(commit_rt.ir_module)
        if commit_config != config:
            raise RuntimeContractError("Compiled DFlash2 commit and draft artifacts have mismatched configs.")

        vocab_file = Path(draft_vocab_path) if draft_vocab_path is not None else (root / "draft_vocab.txt")
        vocab_map = (
            VocabShortlist.from_file(vocab_file, vocab_size=config.vocab_size)
            if vocab_file.is_file()
            else None
        )

        selector_pred = selector_succ = None
        codebook_file = root / "selector_codebooks.safetensors"
        if codebook_file.is_file():
            from safetensors import safe_open

            with safe_open(str(codebook_file), framework="pt", device="cpu") as storage:
                keys = set(storage.keys())
                if "predecessor_codebook" in keys and "successor_codebook" in keys:
                    selector_pred = storage.get_tensor("predecessor_codebook")
                    selector_succ = storage.get_tensor("successor_codebook")

        def embed_fn(token_ids: torch.Tensor) -> torch.Tensor:
            if host_embedding is not None:
                return host_embedding(token_ids.to(device="cpu", dtype=torch.int64))
            if isinstance(target_embed_fn_or_table, torch.Tensor):
                return target_embed_fn_or_table[token_ids.to(device=target_embed_fn_or_table.device, dtype=torch.int64)]
            if callable(target_embed_fn_or_table):
                return target_embed_fn_or_table(token_ids)
            raise RuntimeContractError("CompiledDFlash2DrafterRuntime requires an embedding table or callable.")

        def commit_fn(taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
            out = commit_rt.run(taps, positions)
            return tuple(out) if isinstance(out, (list, tuple)) else (out,)

        def draft_fn(
            block_embeds: torch.Tensor,
            positions: torch.Tensor,
            prefix_ks: list[torch.Tensor],
            prefix_vs: list[torch.Tensor],
        ) -> tuple[torch.Tensor, ...]:
            out = draft_rt.run(block_embeds, positions, *prefix_ks, *prefix_vs)
            return tuple(out) if isinstance(out, (list, tuple)) else (out,)

        return cls(
            config,
            commit_fn=commit_fn,
            draft_fn=draft_fn,
            embed_fn=embed_fn,
            head_weights=target_head_weights,
            device=dev,
            vocab_map=vocab_map,
            selector_pred=selector_pred,
            selector_succ=selector_succ,
        )

    @classmethod
    def from_callables(
        cls,
        config: CompiledDrafterConfig | Mapping[str, Any] | Any,
        *,
        commit_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]],
        draft_fn: Callable[
            [torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]],
            tuple[torch.Tensor, ...] | torch.Tensor,
        ],
        embed_table_or_fn: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
        head_weights: torch.Tensor,
        device: str | torch.device = "cpu",
        vocab_map: VocabShortlist | None = None,
        selector_pred: torch.Tensor | None = None,
        selector_succ: torch.Tensor | None = None,
    ) -> CompiledDFlash2DrafterRuntime:
        """Construct directly from callables (e.g. ``TorchEvaluator`` wrappers)."""
        if isinstance(embed_table_or_fn, torch.Tensor):
            table = embed_table_or_fn

            def embed_fn(ids: torch.Tensor) -> torch.Tensor:
                return table[ids.to(device=table.device, dtype=torch.int64)]
        else:
            embed_fn = embed_table_or_fn
        return cls(
            config,
            commit_fn=commit_fn,
            draft_fn=draft_fn,
            embed_fn=embed_fn,
            head_weights=head_weights,
            device=device,
            vocab_map=vocab_map,
            selector_pred=selector_pred,
            selector_succ=selector_succ,
        )

    def _lookup_embeddings(self, token_ids: list[int]) -> torch.Tensor:
        ids = torch.tensor(token_ids, dtype=torch.int64, device="cpu")
        rows = self._embed_fn(ids)
        return rows.to(device=self.device, dtype=torch.bfloat16).contiguous()

    def reset(self) -> None:
        with self._lock:
            self._end = None
            self.min_pos = 0
            if self.vocab is not None:
                self._apply_shortlist_updates(self.vocab.reset())

    def note_prompt(self, tokens: Any) -> None:
        if self.vocab is not None:
            with self._lock:
                self._apply_shortlist_updates(self.vocab.note_prompt(tokens))

    def note_token(self, token_id: int) -> None:
        if self.vocab is not None:
            with self._lock:
                self._apply_shortlist_updates(self.vocab.note_token(token_id))

    def bind_verify_taps(self, taps: torch.Tensor) -> None:
        del taps

    @torch.inference_mode()
    def commit_taps(self, taps: torch.Tensor, position: int) -> None:
        """Project ``[T, tap_width]`` target taps and write them into the sliding ring."""
        if taps.ndim != 2 or taps.shape[1] != self.config.tap_width:
            raise ValueError(
                f"Expected taps of shape [T, {self.config.tap_width}], got {tuple(taps.shape)}."
            )
        count = int(taps.shape[0])
        if count == 0:
            return
        window = self.config.sliding_window
        if count > window:
            taps = taps[-window:]
            position += count - window
            count = window
        taps_dev = taps.to(device=self.device, dtype=torch.bfloat16).contiguous()
        positions = torch.arange(position, position + count, dtype=torch.int32, device=self.device)
        kv_tuple = self._commit_fn(taps_dev, positions)
        expected = 2 * self.config.num_hidden_layers
        if len(kv_tuple) != expected:
            raise RuntimeContractError(f"Commit artifact returned {len(kv_tuple)} tensors, expected {expected}.")

        slots = torch.arange(position, position + count, dtype=torch.int64, device=self.device) % window
        with self._lock:
            for layer_idx in range(self.config.num_hidden_layers):
                k_new = kv_tuple[2 * layer_idx].to(device=self.device, dtype=torch.bfloat16)
                v_new = kv_tuple[2 * layer_idx + 1].to(device=self.device, dtype=torch.bfloat16)
                self._k_ring[layer_idx].index_copy_(0, slots, k_new)
                self._v_ring[layer_idx].index_copy_(0, slots, v_new)
            end = position + count
            self._end = end if self._end is None else max(self._end, end)
            self.min_pos = max(self.min_pos, max(0, self._end - window))

    def commit_after(self, event: Any, taps: torch.Tensor, position: int, *, stream: Any = None) -> None:
        """Wait for target taps event (via HAL stream if async) and commit into ring."""
        if event is not None and self._commit_stream is not None:
            self._commit_stream.wait_event(event)
            ns = device_namespace(torch, self.device)
            stream_ctx = ns.stream(self._commit_stream) if ns is not None and hasattr(ns, "stream") else None
            with self._hal.device_context(torch, self.device):
                if stream_ctx is not None:
                    with stream_ctx:
                        self.commit_taps(taps, position)
                else:
                    self.commit_taps(taps, position)
            if self._done is not None:
                self._done.record(self._commit_stream)
            return
        self.commit_taps(taps, position)

    def _prefix_kv(self, position: int) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Extract chronological prefix KV tensors for all layers strictly before ``position``."""
        window = self.config.sliding_window
        layers = self.config.num_hidden_layers
        if self._end is None:
            empty_k = [self._k_ring[i, :0] for i in range(layers)]
            empty_v = [self._v_ring[i, :0] for i in range(layers)]
            return empty_k, empty_v
        limit = min(position, self._end)
        start = max(self.min_pos, limit - window)
        if limit <= start:
            empty_k = [self._k_ring[i, :0] for i in range(layers)]
            empty_v = [self._v_ring[i, :0] for i in range(layers)]
            return empty_k, empty_v
        order = torch.arange(start, limit, dtype=torch.int64, device=self.device) % window
        prefix_ks = [self._k_ring[i].index_select(0, order).contiguous() for i in range(layers)]
        prefix_vs = [self._v_ring[i].index_select(0, order).contiguous() for i in range(layers)]
        return prefix_ks, prefix_vs

    def _project_and_select(
        self,
        anchor: int,
        hidden: torch.Tensor,
        sel_hidden: torch.Tensor | None,
    ) -> tuple[list[int], list[float]]:
        hidden_bf16 = hidden.to(device=self.device, dtype=torch.bfloat16)
        if self._shortlist_head is not None and self._shortlist_ids is not None:
            logits = torch.matmul(hidden_bf16, self._shortlist_head.t()).float()
            valid_cols = self._shortlist_ids >= 0
            logits = logits.masked_fill(~valid_cols.unsqueeze(0), float("-inf"))
            col_to_token = self._shortlist_ids
        else:
            assert self._head_dev is not None
            logits = torch.matmul(hidden_bf16, self._head_dev.t()).float()
            col_to_token = None

        if sel_hidden is not None and self._selector_pred is not None and self._selector_succ is not None:
            k = min(max(1, self.config.selector_top_k), int(logits.shape[-1]))
            top_vals, top_cols = torch.topk(logits, k=k, dim=-1)
            cand_ids = (
                col_to_token.index_select(0, top_cols.reshape(-1)).reshape_as(top_cols)
                if col_to_token is not None
                else top_cols.to(torch.int32)
            )
            return candidate_selector_walk_torch(
                anchor, cand_ids, top_vals, sel_hidden, self._selector_pred, self._selector_succ,
            )

        probs = torch.softmax(logits, dim=-1)
        top_probs, top_cols = probs.max(dim=-1)
        top_ids = col_to_token.index_select(0, top_cols) if col_to_token is not None else top_cols
        return [int(tok) for tok in top_ids.tolist()], [float(p) for p in top_probs.tolist()]

    def _run_draft_block(
        self,
        anchor: int,
        position: int,
        *,
        on_queued: Callable[[], None] | None = None,
    ) -> tuple[list[int], list[float]]:
        if self._done is not None:
            cur = self._hal.current_stream(self.device)
            if cur is not None:
                cur.wait_event(self._done)
        block_size = self.config.block_size
        anchor_embed = self._lookup_embeddings([int(anchor)])
        masks = self._mask_embed.unsqueeze(0).expand(block_size - 1, -1)
        block_embeds = torch.cat((anchor_embed, masks), dim=0).contiguous()
        positions = torch.arange(position, position + block_size, dtype=torch.int32, device=self.device)
        with self._lock:
            prefix_ks, prefix_vs = self._prefix_kv(position)
        outputs = self._draft_fn(block_embeds, positions, prefix_ks, prefix_vs)
        if on_queued is not None:
            on_queued()
        if isinstance(outputs, (list, tuple)):
            hidden = outputs[0]
            sel_hidden = outputs[1] if len(outputs) > 1 else None
        else:
            hidden, sel_hidden = outputs, None
        return self._project_and_select(anchor, hidden, sel_hidden)

    @torch.inference_mode()
    def draft(
        self,
        anchor: int,
        position: int,
        *,
        on_queued: Callable[[], None] | None = None,
        defer_anchor: bool = False,
    ) -> list[int]:
        del defer_anchor
        tokens, _ = self._run_draft_block(anchor, position, on_queued=on_queued)
        return tokens

    @torch.inference_mode()
    def draft_with_confidence(
        self,
        anchor: int,
        position: int,
        *,
        on_queued: Callable[[], None] | None = None,
        defer_anchor: bool = False,
    ) -> tuple[list[int], list[float]]:
        del defer_anchor
        return self._run_draft_block(anchor, position, on_queued=on_queued)
