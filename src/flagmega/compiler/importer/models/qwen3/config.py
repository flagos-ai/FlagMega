# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read model dimensions, tensor metadata, and rotation settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from flagmega.errors import ImporterError


@dataclass(frozen=True)
class _FixedTokenBatch:
    """Fixed-token batch for the non-ragged decode and prefill entries.

    The C++ CPU route lowers the legacy ``update_paged_attention_kv_cache`` and
    state-based rotary families; the ragged scheduler metadata has no C++
    implementation. This batch emits one logits row and exposes
    no dynamic shape bucket, so the imported graph keeps the legacy families.
    """

    tokens: int = 1
    logits_rows: int = 1

    @property
    def paged_options(self):
        return {}

    def declaration(self, **kwargs):
        return None


@dataclass(frozen=True)
class Qwen3LayerConfig:
    vocab_size: int
    num_hidden_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    epsilon: float
    rope_theta: float
    max_position_embeddings: int
    padding_idx: int | None
    tie_word_embeddings: bool

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim


def _positive_int(config: Mapping[str, Any], key: str) -> int:
    try:
        value = int(config[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ImporterError(f"Qwen3 config field {key!r} must be a positive integer.") from error
    if value <= 0:
        raise ImporterError(f"Qwen3 config field {key!r} must be positive.")
    return value


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ImporterError("Qwen3 pad_token_id must be an integer or null.")
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ImporterError("Qwen3 pad_token_id must be an integer or null.") from error
