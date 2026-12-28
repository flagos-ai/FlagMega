# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read model dimensions, tensor metadata, and rotation settings."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import pi
from typing import Any

from flagmega.compiler.importer.core.checkpoint import Checkpoint, TensorInfo
from flagmega.compiler.importer.models.qwen3.importer import (
    _optional_int,
    _positive_int,
)
from flagmega.errors import ImporterError
from flagmega.ir import (
    DType,
)


@dataclass(frozen=True)
class Llama3LayerConfig:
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
    rope_scaling: Mapping[str, Any] | None = None

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim


def llama3_inverse_frequencies(config: Llama3LayerConfig) -> tuple[float, ...]:
    """Return the checkpoint's exact FP32 rotary frequency table.

    Llama 3.x replaces the plain ``theta ** (-2i/d)`` schedule with a
    piecewise rescaling around ``original_max_position_embeddings``.  The
    importer materializes the same table HuggingFace derives, computed in
    FP32 exactly as ``transformers`` does, and pins it on the rotary op.
    """
    import torch

    scaling = config.rope_scaling
    if not scaling:
        raise ImporterError("Llama 3 import requires an explicit scaled RoPE schedule.")
    rope_type = str(scaling.get("rope_type", scaling.get("type", "")))
    if rope_type != "llama3":
        raise ImporterError(f"Unsupported Llama RoPE scaling type {rope_type!r}.")
    factor = float(scaling["factor"])
    low_freq_factor = float(scaling["low_freq_factor"])
    high_freq_factor = float(scaling["high_freq_factor"])
    original_max = float(scaling["original_max_position_embeddings"])
    if min(factor, low_freq_factor, high_freq_factor, original_max) <= 0:
        raise ImporterError("Llama RoPE scaling parameters must be positive.")
    exponents = torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
    # Every step below stays in FP32 tensors, exactly like transformers'
    # ``_compute_llama3_parameters``; widening to Python floats would move
    # boundary entries by one ULP.
    inverse = 1.0 / (config.rope_theta**exponents)
    wavelength = 2 * pi / inverse
    low_wavelen = original_max / low_freq_factor
    high_wavelen = original_max / high_freq_factor
    smooth = (original_max / wavelength - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * inverse / factor + smooth * inverse
    # Wavelengths below ``high_wavelen`` keep the base schedule, those above
    # ``low_wavelen`` are divided by the factor, and the band in between is
    # smoothly interpolated.
    band = torch.where(wavelength > low_wavelen, inverse / factor, smoothed)
    return tuple(torch.where(wavelength < high_wavelen, inverse, band).tolist())


def _parse_config(config: Mapping[str, Any]) -> Llama3LayerConfig:
    architectures = tuple(str(value) for value in config.get("architectures", ()))
    if config.get("model_type") != "llama" or "LlamaForCausalLM" not in architectures:
        raise ImporterError("Expected a LlamaForCausalLM checkpoint.")
    if bool(config.get("attention_bias", False)) or bool(config.get("mlp_bias", False)):
        raise ImporterError("Llama import requires bias-free attention and MLP projections.")
    if str(config.get("hidden_act", "silu")) not in {"silu", "swish"}:
        raise ImporterError("Llama import requires the SiLU activation.")
    num_heads = _positive_int(config, "num_attention_heads")
    head_dim = int(config.get("head_dim") or _positive_int(config, "hidden_size") // num_heads)
    result = Llama3LayerConfig(
        vocab_size=_positive_int(config, "vocab_size"),
        num_hidden_layers=_positive_int(config, "num_hidden_layers"),
        hidden_size=_positive_int(config, "hidden_size"),
        intermediate_size=_positive_int(config, "intermediate_size"),
        num_attention_heads=num_heads,
        num_key_value_heads=_positive_int(config, "num_key_value_heads"),
        head_dim=head_dim,
        epsilon=float(config.get("rms_norm_eps", 1e-6)),
        rope_theta=float(config.get("rope_theta", 10_000.0)),
        max_position_embeddings=_positive_int(config, "max_position_embeddings"),
        padding_idx=_optional_int(config.get("pad_token_id")),
        tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        rope_scaling=dict(config["rope_scaling"]) if config.get("rope_scaling") else None,
    )
    if result.query_size != result.hidden_size:
        raise ImporterError("Llama import requires num_attention_heads * head_dim == hidden_size.")
    if result.num_attention_heads % result.num_key_value_heads:
        raise ImporterError("Llama attention heads must be divisible by KV heads.")
    if result.epsilon <= 0 or result.rope_theta <= 0:
        raise ImporterError("Llama RMS epsilon and RoPE theta must be positive.")
    return result


def _discover_layer_prefix(keys: tuple[str, ...], layer: int) -> str:
    suffix = f"layers.{layer}.input_layernorm.weight"
    matches = [key[:-len("input_layernorm.weight")] for key in keys if key.endswith(suffix)]
    if len(matches) != 1:
        raise ImporterError(f"Expected one Llama layer-{layer} namespace, got {matches}.")
    return matches[0]


def _require_tensor(checkpoint: Checkpoint, key: str, shape: tuple[int, ...], dtype: DType) -> TensorInfo:
    info = checkpoint.tensor_info(key)
    if info.shape != shape:
        raise ImporterError(f"Tensor {key!r} must have shape {shape}, got {info.shape}.")
    if info.dtype != dtype:
        raise ImporterError(f"Tensor {key!r} must use {dtype.value}, got {info.dtype.value}.")
    return info
