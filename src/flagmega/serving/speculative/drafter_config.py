# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Metadata contract for compiled speculative drafter programs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from flagmega.errors import RuntimeContractError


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
    draft_variant: str = "dflash2"
    sample_from_anchor: bool = False
    markov_rank: int = 0
    enable_confidence_head: bool = False

    @property
    def draft_tokens(self) -> int:
        return self.block_size if self.sample_from_anchor else self.block_size - 1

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
                draft_variant=str(source.get("draft_variant", "dflash2")),
                sample_from_anchor=bool(source.get("sample_from_anchor", False)),
                markov_rank=int(source.get("markov_rank", 0)),
                enable_confidence_head=bool(source.get("enable_confidence_head", False)),
            )
        if hasattr(source, "to_metadata"):
            return cls.from_source(source.to_metadata())
        raise RuntimeContractError(f"Unsupported DFlash2 drafter config source: {type(source).__name__}.")


def config_from_module(module: Any) -> CompiledDrafterConfig:
    meta = getattr(module, "metadata", {}) or {}
    raw = meta.get("dflash2_config")
    if not isinstance(raw, Mapping):
        raise RuntimeContractError("Compiled DFlash2 artifact is missing 'dflash2_config' metadata.")
    return CompiledDrafterConfig.from_source(raw)
