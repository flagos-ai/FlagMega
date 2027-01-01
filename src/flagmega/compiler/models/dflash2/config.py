# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Configuration schema for generic DFlash2 drafter models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from flagmega.errors import ImporterError


def _positive_int(mapping: Mapping[str, Any], key: str, *, default: int | None = None) -> int:
    raw = mapping.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
        raise ImporterError(f"DFlash2 config {key!r} must be a positive integer, got {raw!r}.")
    return raw


@dataclass(frozen=True)
class DFlash2Config:
    """Self-describing configuration parsed from a DFlash2 checkpoint or artifact."""

    hidden_size: int
    vocab_size: int
    num_hidden_layers: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    sliding_window: int
    block_size: int
    target_layer_ids: tuple[int, ...]
    mask_token_id: int
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    is_causal: bool = True
    output_multiplier: float = 1.0
    hidden_act: str = "silu"
    draft_variant: str = "dflash2"
    sample_from_anchor: bool = False
    markov_rank: int = 0
    enable_confidence_head: bool = False

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.num_hidden_layers <= 0 or self.intermediate_size <= 0:
            raise ImporterError("DFlash2 dimensions and layer count must be positive.")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0 or self.head_dim <= 0:
            raise ImporterError("DFlash2 attention head dimensions must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ImporterError("DFlash2 num_attention_heads must be divisible by num_key_value_heads.")
        if self.sliding_window <= 0:
            raise ImporterError("DFlash2 sliding_window must be positive.")
        if self.block_size < 2:
            raise ImporterError("DFlash2 block_size must be at least 2 (anchor + >=1 draft token).")
        if not self.target_layer_ids:
            raise ImporterError("DFlash2 requires at least one target tap layer.")
        if self.draft_variant not in ("dflash2", "dspark"):
            raise ImporterError(f"Unsupported DFlash2 draft variant {self.draft_variant!r}.")
        no_conv = self.draft_variant == "dspark" and self.conv_kernel_size == self.conv_group_size == 0
        if not no_conv:
            if self.conv_kernel_size <= 0 or self.conv_group_size <= 0:
                raise ImporterError("DFlash2 convolution kernel_size and group_size must be positive.")
            if self.hidden_size % self.conv_group_size != 0:
                raise ImporterError("DFlash2 hidden_size must be divisible by conv_group_size.")
        if self.markov_rank < 0:
            raise ImporterError("DSpark markov_rank must be nonnegative.")
        if self.hidden_act != "silu":
            raise ImporterError(f"Unsupported DFlash2 hidden_act {self.hidden_act!r}; expected 'silu'.")

    @property
    def epsilon(self) -> float:
        return self.rms_norm_eps

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def num_tap_layers(self) -> int:
        return len(self.target_layer_ids)

    @property
    def tap_width(self) -> int:
        return self.hidden_size * self.num_tap_layers

    @property
    def conv_groups(self) -> int:
        return self.hidden_size // self.conv_group_size if self.conv_group_size else 0

    @property
    def conv_proj_rows(self) -> int:
        return 2 * self.conv_kernel_size * self.conv_groups

    @property
    def draft_tokens(self) -> int:
        return self.block_size if self.sample_from_anchor else self.block_size - 1

    @classmethod
    def from_checkpoint_config(cls, raw: Mapping[str, Any]) -> DFlash2Config:
        if not isinstance(raw, Mapping):
            raise ImporterError("DFlash2 config must be a mapping.")
        draft = raw.get("dflash_config", {})
        if not isinstance(draft, Mapping):
            raise ImporterError("DFlash2 dflash_config must be a mapping.")
        hidden_size = _positive_int(raw, "hidden_size")
        num_attention_heads = _positive_int(raw, "num_attention_heads")
        num_key_value_heads = _positive_int(raw, "num_key_value_heads", default=num_attention_heads)
        head_dim = _positive_int(raw, "head_dim", default=hidden_size // num_attention_heads)
        num_hidden_layers = _positive_int(raw, "num_hidden_layers")
        target_layers_raw = draft.get("target_layer_ids", raw.get("target_layer_ids"))
        if not isinstance(target_layers_raw, (list, tuple)) or not target_layers_raw:
            raise ImporterError("DFlash2 config must declare non-empty target_layer_ids.")
        target_layer_ids = tuple(int(layer) for layer in target_layers_raw)
        dspark = "Qwen3DSparkModel" in (raw.get("architectures") or ())
        if dspark and raw.get("sliding_window") is None:
            sliding_window = 4096
        else:
            sliding_window = _positive_int(raw, "sliding_window", default=raw.get("max_position_embeddings", 2048))
        block_size = _positive_int(draft, "block_size", default=raw.get("block_size", 8))
        conv_defaults = (0, 0) if dspark else (2, 16)
        conv_sizes = []
        for key, default in zip(("conv_kernel_size", "conv_group_size"), conv_defaults, strict=True):
            value = draft.get(key, raw.get(key, default))
            if type(value) is not int:
                raise ImporterError(f"DFlash2 config {key!r} must be an integer, got {value!r}.")
            conv_sizes.append(value)
        selector_rank = int(draft.get("selector_rank", raw.get("selector_rank", 0)))
        selector_top_k = int(draft.get("selector_top_k", raw.get("selector_top_k", 0)))
        mask_token_id = int(draft.get("mask_token_id", raw.get("mask_token_id", 0)))
        return cls(
            hidden_size=hidden_size,
            vocab_size=_positive_int(raw, "vocab_size"),
            num_hidden_layers=num_hidden_layers,
            intermediate_size=_positive_int(raw, "intermediate_size"),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            rope_theta=float((raw.get("rope_parameters") or {}).get("rope_theta", raw.get("rope_theta", 1e7))),
            sliding_window=sliding_window,
            block_size=block_size,
            target_layer_ids=target_layer_ids,
            mask_token_id=mask_token_id,
            conv_kernel_size=conv_sizes[0],
            conv_group_size=conv_sizes[1],
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
            is_causal=bool(raw.get("is_causal", not dspark)),
            output_multiplier=float(draft.get("output_multiplier", raw.get("output_multiplier", 1.0))),
            hidden_act=str(raw.get("hidden_act", "silu")),
            draft_variant="dspark" if dspark else "dflash2",
            sample_from_anchor=bool(draft.get("sample_from_anchor", raw.get("sample_from_anchor", dspark))),
            markov_rank=int(draft.get("markov_rank", raw.get("markov_rank", 0))),
            enable_confidence_head=bool(draft.get("enable_confidence_head", raw.get("enable_confidence_head", False))),
        )

    def to_metadata(self) -> dict[str, Any]:
        return {**asdict(self), "target_layer_ids": list(self.target_layer_ids)}
