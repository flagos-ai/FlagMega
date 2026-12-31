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
                hidden_size=int(source["hidden_size"]), vocab_size=int(source["vocab_size"]),
                num_hidden_layers=int(source["num_hidden_layers"]),
                num_key_value_heads=int(source["num_key_value_heads"]), head_dim=int(source["head_dim"]),
                sliding_window=int(source["sliding_window"]), block_size=int(source["block_size"]),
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


def _load_commit_step(root: Path, config: CompiledDrafterConfig, dev: torch.device, commit_stream: Any, load_artifact):
    if not (root / "commit_step" / "artifact.json").is_file():
        return None
    cs_rt = load_artifact(root / "commit_step", device=dev)
    if commit_stream is not None:
        cs_rt._fixed_graph_stream = commit_stream
    cs_outs = tuple(
        torch.empty((config.block_size, config.num_key_value_heads, config.head_dim), dtype=torch.bfloat16, device=dev)
        for _ in range(2 * config.num_hidden_layers)
    )
    hal = device_hal_for_device(torch, dev)
    cs_handle = hal.stream_handle(commit_stream) if commit_stream is not None else None

    def commit_step_fn(taps: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, ...]:
        args = (taps, positions, *cs_outs)
        if not cs_rt.prepared:
            cs_rt.prepare(*args)
        cs_rt.run_into(*args, stream=cs_handle)
        return cs_outs

    return commit_step_fn


def _load_selector_codebooks(root: Path) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    codebook_file = root / "selector_codebooks.safetensors"
    if not codebook_file.is_file():
        return None, None
    from safetensors import safe_open

    with safe_open(str(codebook_file), framework="pt", device="cpu") as storage:
        keys = set(storage.keys())
        if "predecessor_codebook" in keys and "successor_codebook" in keys:
            return storage.get_tensor("predecessor_codebook"), storage.get_tensor("successor_codebook")
    return None, None


class CompiledDFlash2DrafterRuntime:
    """Generic DFlash2 drafter executing compiled FlagMega ``commit`` & ``draft`` artifacts."""

    def __init__(
        self, config: CompiledDrafterConfig | Mapping[str, Any] | Any, *,
        commit_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]],
        draft_fn: Callable[..., tuple[torch.Tensor, ...] | torch.Tensor],
        embed_fn: Callable[[torch.Tensor], torch.Tensor], head_weights: torch.Tensor,
        device: str | torch.device = "cpu", vocab_map: VocabShortlist | None = None,
        selector_pred: torch.Tensor | None = None, selector_succ: torch.Tensor | None = None,
        ring_abi: bool = False,
        commit_step_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]] | None = None,
        commit_stream: Any = None,
    ) -> None:
        self.config = CompiledDrafterConfig.from_source(config)
        self.device = torch.device(device)
        self._hal = device_hal_for_device(torch, self.device)
        self._commit_fn, self._draft_fn, self._embed_fn = commit_fn, draft_fn, embed_fn
        self._commit_step_fn = commit_step_fn
        self._ring_abi = ring_abi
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
        if self.device.type != "cpu":
            head_ref = self._shortlist_head if self._shortlist_head is not None else self._head_dev
            assert head_ref is not None
            torch.matmul(
                torch.zeros((1, self.config.hidden_size), dtype=torch.bfloat16, device=self.device),
                head_ref[:16].t(),
            )
        self._selector_pred = (
            None if selector_pred is None else selector_pred.to(device="cpu", dtype=torch.bfloat16).contiguous()
        )
        self._selector_succ = (
            None if selector_succ is None else selector_succ.to(device="cpu", dtype=torch.bfloat16).contiguous()
        )
        self._lock, self._done = RLock(), self._hal.create_event()
        self._commit_stream = commit_stream if commit_stream is not None else self._hal.create_stream(self.device)
        cfg = self.config
        self._k_ring = torch.zeros(
            (cfg.num_hidden_layers, cfg.sliding_window, cfg.num_key_value_heads, cfg.head_dim),
            dtype=torch.bfloat16, device=self.device,
        )
        self._v_ring = torch.zeros_like(self._k_ring)
        self._k_views = [self._k_ring[i] for i in range(cfg.num_hidden_layers)]
        self._v_views = [self._v_ring[i] for i in range(cfg.num_hidden_layers)]
        self._mask_embed = self._lookup_embeddings([cfg.mask_token_id])[0]
        self._block_embeds = torch.empty((cfg.block_size, cfg.hidden_size), dtype=torch.bfloat16, device=self.device)
        self._block_embeds[1:].copy_(self._mask_embed.unsqueeze(0))
        self._pos_offsets = torch.arange(cfg.block_size, dtype=torch.int32, device=self.device)
        self._positions = torch.empty((cfg.block_size,), dtype=torch.int32, device=self.device)
        self._prefix_bounds = torch.zeros((2,), dtype=torch.int32, device=self.device)
        self._prefix_bounds_cpu = torch.zeros((2,), dtype=torch.int32)
        self._commit_taps = (
            torch.zeros((cfg.block_size, cfg.tap_width), dtype=torch.bfloat16, device=self.device)
            if commit_step_fn is not None else None
        )
        self._commit_pos = (
            torch.zeros((cfg.block_size,), dtype=torch.int32, device=self.device)
            if commit_step_fn is not None else None
        )
        self._end: int | None = None
        self.min_pos = 0
        self.defer_anchor_admission = False

    def _init_shortlist_buffers(self) -> None:
        assert self.vocab is not None
        rows = self.vocab.head_rows
        self._shortlist_head = torch.zeros((rows, self.config.hidden_size), dtype=torch.bfloat16, device=self.device)
        self._shortlist_ids = torch.full((rows,), -1, dtype=torch.int32, device=self.device)
        base_idx = torch.tensor(self.vocab.base_ids, dtype=torch.int64, device=self._head_cpu.device)
        self._shortlist_head[:self.vocab.base_rows].copy_(
            self._head_cpu.index_select(0, base_idx).to(dtype=torch.bfloat16),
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
                self._shortlist_head[slot].copy_(self._head_cpu[token].to(device=self.device, dtype=torch.bfloat16))
                self._shortlist_ids[slot] = token

    @property
    def hidden_size(self) -> int: return self.config.hidden_size

    @property
    def tap_layers(self) -> tuple[int, ...]: return self.config.target_layer_ids

    @property
    def tap_width(self) -> int: return self.config.tap_width

    @property
    def window(self) -> int: return self.config.sliding_window

    @property
    def block_size(self) -> int: return self.config.block_size

    @classmethod
    def load(
        cls, artifact_dir: str | Path,
        target_embed_fn_or_table: Callable[[torch.Tensor], torch.Tensor] | torch.Tensor | None,
        target_head_weights: torch.Tensor, *, draft_vocab_path: str | Path | None = None,
        device: str | torch.device = "cpu", host_embedding: Callable[[torch.Tensor], torch.Tensor] | None = None,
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
        vocab_map = VocabShortlist.from_file(vocab_file, vocab_size=config.vocab_size) if vocab_file.is_file() else None
        selector_pred, selector_succ = _load_selector_codebooks(root)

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

        commit_stream = device_hal_for_device(torch, dev).create_stream(dev)
        commit_step_fn = _load_commit_step(root, config, dev, commit_stream, load_artifact)

        draft_meta = getattr(draft_rt.ir_module, "metadata", {}) or {}
        ring_abi = bool(draft_meta.get("dflash2_ring_abi"))
        if ring_abi:
            dt = config.block_size - 1
            outs = [torch.empty((dt, config.hidden_size), dtype=torch.bfloat16, device=dev)]
            if draft_meta.get("has_selector") and config.selector_rank > 0:
                outs.append(torch.empty((dt, config.selector_rank), dtype=torch.bfloat16, device=dev))
            draft_outs = tuple(outs)

            def draft_fn(block_embeds, positions, prefix_bounds, prefix_ks, prefix_vs) -> tuple[torch.Tensor, ...]:
                args = (block_embeds, positions, prefix_bounds, *prefix_ks, *prefix_vs, *draft_outs)
                if not draft_rt.prepared:
                    draft_rt.prepare(*args)
                draft_rt.run_into(*args)
                return draft_outs
        else:
            def draft_fn(block_embeds, positions, prefix_ks, prefix_vs) -> tuple[torch.Tensor, ...]:
                out = draft_rt.run(block_embeds, positions, *prefix_ks, *prefix_vs)
                return tuple(out) if isinstance(out, (list, tuple)) else (out,)

        return cls(
            config, commit_fn=commit_fn, draft_fn=draft_fn, embed_fn=embed_fn,
            head_weights=target_head_weights, device=dev, vocab_map=vocab_map,
            selector_pred=selector_pred, selector_succ=selector_succ, ring_abi=ring_abi,
            commit_step_fn=commit_step_fn, commit_stream=commit_stream,
        )

    @classmethod
    def from_callables(
        cls, config: CompiledDrafterConfig | Mapping[str, Any] | Any, *,
        commit_fn: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, ...]],
        draft_fn: Callable[..., tuple[torch.Tensor, ...] | torch.Tensor],
        embed_table_or_fn: torch.Tensor | Callable[[torch.Tensor], torch.Tensor],
        head_weights: torch.Tensor, device: str | torch.device = "cpu",
        vocab_map: VocabShortlist | None = None, selector_pred: torch.Tensor | None = None,
        selector_succ: torch.Tensor | None = None, ring_abi: bool = False,
    ) -> CompiledDFlash2DrafterRuntime:
        """Construct directly from callables (e.g. ``TorchEvaluator`` wrappers)."""
        embed_fn = (
            (lambda ids, t=embed_table_or_fn: t[ids.to(device=t.device, dtype=torch.int64)])
            if isinstance(embed_table_or_fn, torch.Tensor) else embed_table_or_fn
        )
        return cls(
            config, commit_fn=commit_fn, draft_fn=draft_fn, embed_fn=embed_fn,
            head_weights=head_weights, device=device, vocab_map=vocab_map,
            selector_pred=selector_pred, selector_succ=selector_succ, ring_abi=ring_abi,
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
            raise ValueError(f"Expected taps of shape [T, {self.config.tap_width}], got {tuple(taps.shape)}.")
        count = int(taps.shape[0])
        if count == 0:
            return
        window = self.config.sliding_window
        if count > window:
            taps, position, count = taps[-window:], position + count - window, window
        if count > 512 and (self._commit_step_fn is None or count > self.config.block_size):
            for offset in range(0, count, 512):
                self.commit_taps(taps[offset:min(offset + 512, count)], position + offset)
            return
        if (
            self._commit_step_fn is not None and count <= self.config.block_size
            and (self._commit_stream is None or self._hal.current_stream(self.device) == self._commit_stream)
        ):
            assert self._commit_taps is not None and self._commit_pos is not None
            self._commit_taps[:count].copy_(taps)
            torch.add(self._pos_offsets, int(position), out=self._commit_pos)
            kv_tuple = self._commit_step_fn(self._commit_taps, self._commit_pos)
        else:
            taps_dev = taps.to(device=self.device, dtype=torch.bfloat16).contiguous()
            positions = torch.arange(position, position + count, dtype=torch.int32, device=self.device)
            kv_tuple = self._commit_fn(taps_dev, positions)
        expected = 2 * self.config.num_hidden_layers
        if len(kv_tuple) != expected:
            raise RuntimeContractError(f"Commit artifact returned {len(kv_tuple)} tensors, expected {expected}.")

        slot0 = position % window
        contiguous = slot0 + count <= window
        slots = None if contiguous else (
            torch.arange(position, position + count, dtype=torch.int64, device=self.device) % window
        )
        with self._lock:
            for layer_idx in range(self.config.num_hidden_layers):
                k_new, v_new = kv_tuple[2 * layer_idx][:count], kv_tuple[2 * layer_idx + 1][:count]
                if contiguous:
                    self._k_ring[layer_idx, slot0:slot0 + count].copy_(k_new)
                    self._v_ring[layer_idx, slot0:slot0 + count].copy_(v_new)
                else:
                    assert slots is not None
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
        window, layers = self.config.sliding_window, self.config.num_hidden_layers
        limit = 0 if self._end is None else min(position, self._end)
        start = max(self.min_pos, limit - window)
        if limit <= start:
            return [self._k_ring[i, :0] for i in range(layers)], [self._v_ring[i, :0] for i in range(layers)]
        order = torch.arange(start, limit, dtype=torch.int64, device=self.device) % window
        return (
            [self._k_ring[i].index_select(0, order).contiguous() for i in range(layers)],
            [self._v_ring[i].index_select(0, order).contiguous() for i in range(layers)],
        )

    def _project_and_select(
        self, anchor: int, hidden: torch.Tensor, sel_hidden: torch.Tensor | None,
    ) -> tuple[list[int], list[float]]:
        hidden_bf16 = hidden.to(device=self.device, dtype=torch.bfloat16)
        if self._shortlist_head is not None and self._shortlist_ids is not None:
            logits = torch.matmul(hidden_bf16, self._shortlist_head.t())
            valid_cols = self._shortlist_ids >= 0
            logits.masked_fill_(~valid_cols.unsqueeze(0), float("-inf"))
            col_to_token = self._shortlist_ids
        else:
            assert self._head_dev is not None
            logits = torch.matmul(hidden_bf16, self._head_dev.t())
            col_to_token = None

        if sel_hidden is not None and self._selector_pred is not None and self._selector_succ is not None:
            k = min(max(1, self.config.selector_top_k), int(logits.shape[-1]))
            top_vals, top_cols = torch.topk(logits, k=k, dim=-1)
            cand_ids = (
                col_to_token.index_select(0, top_cols.reshape(-1)).reshape_as(top_cols)
                if col_to_token is not None else top_cols.to(torch.int32)
            )
            return candidate_selector_walk_torch(
                anchor, cand_ids.to(device="cpu"), top_vals.float().to(device="cpu"),
                sel_hidden.to(device="cpu"), self._selector_pred, self._selector_succ,
            )

        probs = torch.softmax(logits.float(), dim=-1)
        top_probs, top_cols = probs.max(dim=-1)
        top_ids = col_to_token.index_select(0, top_cols) if col_to_token is not None else top_cols
        return [int(tok) for tok in top_ids.tolist()], [float(p) for p in top_probs.tolist()]

    def _run_draft_block(
        self, anchor: int, position: int, *,
        on_queued: Callable[[], None] | None = None, defer_anchor: bool = False,
    ) -> tuple[list[int], list[float]]:
        if self.vocab is not None and not defer_anchor:
            self.note_token(anchor)
        if self._done is not None:
            cur = self._hal.current_stream(self.device)
            if cur is not None:
                cur.wait_event(self._done)
        anchor_embed = self._lookup_embeddings([int(anchor)])
        self._block_embeds[0].copy_(anchor_embed[0])
        torch.add(self._pos_offsets, int(position), out=self._positions)
        if self._ring_abi:
            with self._lock:
                limit = 0 if self._end is None else min(position, self._end)
                start = max(self.min_pos, limit - self.config.sliding_window) if limit > 0 else 0
                if limit <= start:
                    start, limit = 0, 0
                self._prefix_bounds_cpu[0], self._prefix_bounds_cpu[1] = start, limit
                self._prefix_bounds.copy_(self._prefix_bounds_cpu, non_blocking=True)
                outputs = self._draft_fn(
                    self._block_embeds, self._positions, self._prefix_bounds, self._k_views, self._v_views,
                )
        else:
            with self._lock:
                prefix_ks, prefix_vs = self._prefix_kv(position)
            outputs = self._draft_fn(self._block_embeds, self._positions, prefix_ks, prefix_vs)
        if on_queued is not None:
            on_queued()
        if isinstance(outputs, (list, tuple)):
            hidden, sel_hidden = outputs[0], (outputs[1] if len(outputs) > 1 else None)
        else:
            hidden, sel_hidden = outputs, None
        return self._project_and_select(anchor, hidden, sel_hidden)

    @torch.inference_mode()
    def draft(
        self, anchor: int, position: int, *, on_queued: Callable[[], None] | None = None, defer_anchor: bool = False,
    ) -> list[int]:
        return self._run_draft_block(anchor, position, on_queued=on_queued, defer_anchor=defer_anchor)[0]

    @torch.inference_mode()
    def draft_with_confidence(
        self, anchor: int, position: int, *, on_queued: Callable[[], None] | None = None, defer_anchor: bool = False,
    ) -> tuple[list[int], list[float]]:
        return self._run_draft_block(anchor, position, on_queued=on_queued, defer_anchor=defer_anchor)
