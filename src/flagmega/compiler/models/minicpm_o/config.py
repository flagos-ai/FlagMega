# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-o 5.5 text configuration and compressed-tensors contract."""

from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.compiler.models.qwen3_5.config import Qwen35MoeConfig
from flagmega.errors import ImporterError
from flagmega.ir import tensor_type

MODEL_PREFIX = "llm.model."
HEAD_KEY = "llm.lm_head.weight"
TAP_LAYERS = (3, 11, 19, 27, 35)
NVFP4_FORMAT = "nvfp4-pack-quantized"


@dataclass(frozen=True)
class MiniCpmOConfig(Qwen35MoeConfig):
    eos_token_id: int
    max_position_embeddings: int

    @classmethod
    def parse(cls, source):
        quant = source.get("quantization_config")
        if (not isinstance(quant, Mapping) or quant.get("quant_method") != "compressed-tensors"
                or quant.get("format") != NVFP4_FORMAT):
            raise ImporterError(f"MiniCPMO requires compressed-tensors {NVFP4_FORMAT} weights.")
        groups = quant.get("config_groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ImporterError("MiniCPMO NVFP4 requires a nonempty quantization group map.")
        for group in groups.values():
            weights = group.get("weights") if isinstance(group, Mapping) else None
            if (not isinstance(weights, Mapping) or group.get("format", NVFP4_FORMAT) != NVFP4_FORMAT
                    or weights.get("type") != "float" or weights.get("num_bits") != 4
                    or weights.get("group_size") != 16 or weights.get("strategy") != "tensor_group"
                    or weights.get("dynamic", False) or weights.get("symmetric", True) is not True):
                raise ImporterError("MiniCPMO NVFP4 requires symmetric, static group-16 float4 weight scales.")
        if source.get("text_model_type") != "qwen3_5_moe_text":
            raise ImporterError("MiniCPMO requires a Qwen3.5 MoE text backbone.")
        text = {key: value for key, value in source.items() if key != "quantization_config"}
        backbone = Qwen35MoeConfig.parse(text)
        eos = source.get("eos_token_id")
        context = source.get("max_position_embeddings")
        if (type(eos) is not int or not 0 <= eos < backbone.vocab_size or type(context) is not int
                or context <= 0 or backbone.tie_word_embeddings):
            raise ImporterError("MiniCPMO requires a valid EOS, context limit, and untied language-model head.")
        return cls(**vars(backbone), eos_token_id=eos, max_position_embeddings=context)

    def weight_types(self, kind):
        weights = super().weight_types(kind)
        if kind == "linear_attention":
            weights["linear_attn.A_log"] = tensor_type("bfloat16", (self.num_value_heads,))
            weights["linear_attn.norm.weight"] = tensor_type("bfloat16", (self.value_head_dim,))
        return weights
