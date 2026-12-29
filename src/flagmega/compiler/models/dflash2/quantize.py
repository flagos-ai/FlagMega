# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline group-32 symmetric INT8 (q8_0) quantization for DFlash2 checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

from flagmega.compiler.core.importer.core.checkpoint import (
    Checkpoint,
    MemoryCheckpoint,
    TensorInfo,
    checkpoint_from_path,
)
from flagmega.compiler.models.dflash2.config import DFlash2Config
from flagmega.ir import DType

_LINEAR_SUFFIXES = (
    "fc.weight",
    "candidate_selector.hidden_projection.weight",
)
_LAYER_LINEAR_SUFFIXES = (
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
)


def quantize_group32_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight ``[N, K]`` (``K % 32 == 0``) into ``(int8 codes, fp16 scales)``."""
    import torch

    if weight.ndim != 2 or weight.shape[1] % 32 != 0:
        raise ValueError(f"Group-32 INT8 requires 2D weight with K % 32 == 0, got {tuple(weight.shape)}.")
    rows, width = weight.shape
    grouped = weight.detach().to(device="cpu", dtype=torch.float32).reshape(rows, width // 32, 32)
    scales = grouped.abs().amax(dim=2) / 127.0
    inv = torch.where(scales > 0, scales.reciprocal(), torch.zeros_like(scales))
    scaled = grouped * inv.unsqueeze(2)
    # Q8_0 symmetric rounding half away from zero, stored as uint8 bits (int8 view).
    codes = (scaled.sign() * (scaled.abs() + 0.5).floor()).clamp(-127.0, 127.0).to(torch.int8)
    return codes.view(torch.uint8).reshape(rows, width).contiguous(), scales.to(torch.float16).contiguous()


def quantize_dflash2_checkpoint_q8_0(checkpoint: Checkpoint | str | Path) -> MemoryCheckpoint:
    """Convert a BF16 DFlash2 checkpoint into a ``q8_0`` group-32 quantized ``MemoryCheckpoint``."""
    source = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
    config = DFlash2Config.from_checkpoint_config(source.config)
    prefix = "model." if "model.fc.weight" in source.keys else ""
    quantize_keys: set[str] = {f"{prefix}{suffix}" for suffix in _LINEAR_SUFFIXES}
    for idx in range(config.num_hidden_layers):
        for suffix in _LAYER_LINEAR_SUFFIXES:
            quantize_keys.add(f"{prefix}layers.{idx}.{suffix}")

    infos: dict[str, TensorInfo] = {}
    values: dict[str, Any] = {}
    for key in sorted(source.keys):
        tensor = source.load_tensor(key)
        if key in quantize_keys and tensor.ndim == 2 and tensor.shape[1] % 32 == 0:
            codes, scales = quantize_group32_int8(tensor)
            codes_key, scales_key = f"{key}.codes", f"{key}.scales"
            values[codes_key] = codes
            values[scales_key] = scales
            infos[codes_key] = TensorInfo(key=codes_key, dtype=DType.UINT8, shape=tuple(codes.shape), source="memory")
            infos[scales_key] = TensorInfo(
                key=scales_key, dtype=DType.FLOAT16, shape=tuple(scales.shape), source="memory",
            )
        else:
            info = source.tensor_info(key)
            values[key] = tensor
            infos[key] = TensorInfo(key=key, dtype=info.dtype, shape=tuple(tensor.shape), source="memory")

    out_config = dict(source.config) if isinstance(source.config, Mapping) else {}
    out_config["weight_quantization"] = "q8_0"
    return MemoryCheckpoint(config=out_config, tensors=infos, values=values)
