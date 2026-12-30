# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated tests for the Pi0.5 NVFP4 vision-language prefix and diffusion expert importer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.compiler.models.pi0p5 import (
    ACTION_TOKENS,
    ACTION_WIDTH,
    EXPERT,
    EXPERT_WIDTH,
    GEMMA_LAYERS,
    HEAD_WIDTH,
    LANGUAGE,
    MODEL_TYPE,
    PALIGEMMA,
    VISION,
    VISION_LAYERS,
    identify_component,
    import_pi0p5,
)
from flagmega.ir import DType, verify_module


@dataclass(frozen=True)
class _FakeInfo:
    key: str
    dtype: DType
    shape: tuple[int, ...]
    source: str = "synthetic.safetensors"


@dataclass(frozen=True)
class _FakeByteRange:
    path: Path
    offset: int
    nbytes: int


class _SyntheticPi0p5Source:
    """In-memory CheckpointSource metadata stub for Pi0.5 (no torch/GPU required)."""

    def __init__(self, marker_path: Path) -> None:
        raw_meta = json.dumps({"format": "nvfp4", "scale_layout": "row_major"}).encode("utf-8")
        marker_path.write_bytes(raw_meta)
        self._marker_range = _FakeByteRange(path=marker_path, offset=0, nbytes=len(raw_meta))
        self._tensors: dict[str, _FakeInfo] = {}
        self._add(VISION + "embeddings.patch_embedding.weight", DType.BFLOAT16, (1152, 588))
        self._add(VISION + "embeddings.patch_embedding.bias", DType.BFLOAT16, (1152,))
        self._add(VISION + "embeddings.position_embedding.weight", DType.BFLOAT16, (256, 1152))
        self._add(VISION + "post_layernorm.weight", DType.BFLOAT16, (1152,))
        self._add(VISION + "post_layernorm.bias", DType.BFLOAT16, (1152,))
        for i in range(VISION_LAYERS):
            p = f"{VISION}encoder.layers.{i}."
            self._add(p + "layer_norm1.weight", DType.BFLOAT16, (1152,))
            self._add(p + "layer_norm1.bias", DType.BFLOAT16, (1152,))
            self._add(p + "layer_norm2.weight", DType.BFLOAT16, (1152,))
            self._add(p + "layer_norm2.bias", DType.BFLOAT16, (1152,))
            for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
                self._add_nvfp4(p + "self_attn." + proj, 1152, 1152, bias=True)
            self._add_nvfp4(p + "mlp.fc1", 4304, 1152, bias=True)
            self._add_nvfp4(p + "mlp.fc2", 1152, 4304, bias=True)
        self._add_nvfp4(PALIGEMMA + "model.multi_modal_projector.linear", 2048, 1152, bias=True)
        self._add(PALIGEMMA + "lm_head.weight", DType.BFLOAT16, (257152, 2048))
        for i in range(GEMMA_LAYERS):
            p = f"{LANGUAGE}layers.{i}."
            self._add(p + "input_layernorm.weight", DType.BFLOAT16, (2048,))
            self._add(p + "post_attention_layernorm.weight", DType.BFLOAT16, (2048,))
            self._add_nvfp4(p + "self_attn.q_proj", 8 * HEAD_WIDTH, 2048)
            self._add_nvfp4(p + "self_attn.k_proj", HEAD_WIDTH, 2048)
            self._add_nvfp4(p + "self_attn.v_proj", HEAD_WIDTH, 2048)
            self._add_nvfp4(p + "self_attn.o_proj", 2048, 8 * HEAD_WIDTH)
            self._add_nvfp4(p + "mlp.gate_proj", 16384, 2048)
            self._add_nvfp4(p + "mlp.up_proj", 16384, 2048)
            self._add_nvfp4(p + "mlp.down_proj", 2048, 16384)
        self._add("model.action_in_proj.weight", DType.BFLOAT16, (EXPERT_WIDTH, ACTION_WIDTH))
        self._add("model.action_in_proj.bias", DType.BFLOAT16, (EXPERT_WIDTH,))
        self._add("model.action_out_proj.weight", DType.BFLOAT16, (ACTION_WIDTH, EXPERT_WIDTH))
        self._add("model.action_out_proj.bias", DType.BFLOAT16, (ACTION_WIDTH,))
        for i in range(GEMMA_LAYERS):
            p = f"{EXPERT}layers.{i}."
            self._add_nvfp4(p + "self_attn.q_proj", 8 * HEAD_WIDTH, EXPERT_WIDTH)
            self._add_nvfp4(p + "self_attn.k_proj", HEAD_WIDTH, EXPERT_WIDTH)
            self._add_nvfp4(p + "self_attn.v_proj", HEAD_WIDTH, EXPERT_WIDTH)
            self._add_nvfp4(p + "self_attn.o_proj", EXPERT_WIDTH, 8 * HEAD_WIDTH)
            self._add_nvfp4(p + "mlp.gate_proj", 4096, EXPERT_WIDTH)
            self._add_nvfp4(p + "mlp.up_proj", 4096, EXPERT_WIDTH)
            self._add_nvfp4(p + "mlp.down_proj", EXPERT_WIDTH, 4096)
        self.keys = frozenset(self._tensors)

    def _add(self, key: str, dtype: DType, shape: tuple[int, ...]) -> None:
        self._tensors[key] = _FakeInfo(key=key, dtype=dtype, shape=shape)

    def _add_nvfp4(self, prefix: str, n: int, k: int, *, bias: bool = False) -> None:
        self._add(prefix + ".weight", DType.UINT8, (n, k // 2))
        self._add(prefix + ".weight_scale", DType.FLOAT8_E4M3FN, (n, k // 16))
        self._add(prefix + ".weight_scale_2", DType.FLOAT32, ())
        self._add(prefix + ".comfy_quant", DType.UINT8, (self._marker_range.nbytes,))
        if bias:
            self._add(prefix + ".bias", DType.BFLOAT16, (n,))

    def tensor_info(self, key: str) -> _FakeInfo:
        return self._tensors[key]

    def tensor_byte_range(self, key: str) -> _FakeByteRange:
        assert key.endswith(".comfy_quant")
        return self._marker_range


def test_identify_component_matches_and_rejects() -> None:
    required = {
        VISION + "embeddings.patch_embedding.weight",
        EXPERT + "layers.0.self_attn.q_proj.weight",
        "model.action_in_proj.weight",
        "model.action_out_proj.weight",
    }
    assert identify_component(required) == {"model_type": MODEL_TYPE}
    assert identify_component(required - {"model.action_out_proj.weight"}) == {}


def test_import_pi0p5_builds_verified_prefix_and_expert_entries(tmp_path: Path) -> None:
    source = _SyntheticPi0p5Source(tmp_path / "comfy_quant.bin")
    module = import_pi0p5(source, revision="synthetic", batch=RaggedBatch(13, 1))
    verify_module(module)
    entries = {fn.name: fn for fn in module.functions}
    assert set(entries) == {"prefix", "expert_step"}
    assert module.metadata["model_type"] == MODEL_TYPE
    assert len(entries["prefix"].outputs) == 2 * GEMMA_LAYERS
    assert len(entries["expert_step"].outputs) == 1
    out_node = module.node_map[entries["expert_step"].outputs[0]]
    assert tuple(d.fixed_value for d in out_node.type.shape) == (ACTION_TOKENS, ACTION_WIDTH)
