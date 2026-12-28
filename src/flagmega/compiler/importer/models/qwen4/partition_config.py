# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Parse the partitionable Qwen4 GGML graph configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass

from flagmega.compiler.importer.models.qwen3_5.common import _positive_int
from flagmega.errors import ImporterError


@dataclass(frozen=True)
class Qwen4ExpConfig:
    vocab_size: int
    num_hidden_layers: int
    hidden_size: int
    hc_count: int
    hc_low_rank: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    epsilon: float
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    layer_types: tuple[str, ...]
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    shared_expert_gated: bool = True
    norm_topk_prob: bool = True
    padding_idx: int | None = None
    linear_output_gate: str = "sigmoid"
    linear_qk_norm_mode: str = "add"
    linear_qk_norm_epsilon: float = 1e-6
    ple_layers: tuple[int, ...] = ()
    ple_embed_dim: int = 0
    ple_ngram_size: int = 3
    ple_conv_kernel: int = 4
    indexer_budget: int = 2048

    @property
    def hc_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def key_dim(self) -> int:
        return self.num_key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        return self.num_value_heads * self.value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def ple_expanded_kernel(self) -> int:
        return (self.ple_conv_kernel - 1) * self.ple_ngram_size + 1

    @classmethod
    def parse(cls, source) -> Qwen4ExpConfig:
        text = source.get("text_config", source)
        vocab = _positive_int(text, "vocab_size")
        layers = _positive_int(text, "num_hidden_layers")
        hidden = _positive_int(text, "hidden_size")
        hc_count = _positive_int(text, "hc_count")
        hc_low_rank = _positive_int(text, "hc_low_rank")
        key_heads = _positive_int(text, "linear_num_key_heads")
        value_heads = _positive_int(text, "linear_num_value_heads")
        key_head_dim = _positive_int(text, "linear_key_head_dim")
        value_head_dim = _positive_int(text, "linear_value_head_dim")
        conv_kernel = _positive_int(text, "linear_conv_kernel_dim")
        heads = _positive_int(text, "num_attention_heads")
        kv_heads = _positive_int(text, "num_key_value_heads")
        head_dim = _positive_int(text, "head_dim")
        epsilon = float(text.get("rms_norm_eps", 1e-6))
        rope_theta = float(text.get("rope_theta", 10000000.0))
        rotary_factor = float(text.get("partial_rotary_factor", 0.25))
        rotary_dim = head_dim * rotary_factor
        if not rotary_dim.is_integer() or int(rotary_dim) <= 0 or int(rotary_dim) % 2:
            raise ImporterError("Invalid Qwen4Exp rotary_dim.")
        kinds = tuple(text.get("layer_types") or ())
        if len(kinds) != layers or any(k not in ("linear_attention", "full_attention") for k in kinds):
            raise ImporterError("Qwen4Exp layer_types must describe every trunk layer.")
        if not math.isfinite(epsilon) or epsilon <= 0 or not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ImporterError("Qwen4Exp epsilon and rope_theta must be positive and finite.")
        ple = text.get("ple") or {}
        ple_layers = tuple(int(i) for i in (ple.get("layers") or ()))
        ple_embed_dim = int(ple.get("embed_dim", 0) or 0)
        ple_ngram_size = int(ple.get("ngram_size", 3) or 3)
        ple_conv_kernel = int(ple.get("conv_kernel", 4) or 4)
        raw_budget = text.get("indexer_budget", 2048)
        indexer_budget = 2048 if raw_budget is None else int(raw_budget)
        if indexer_budget <= 0:
            raise ImporterError("Qwen4Exp indexer_budget must be a positive integer.")
        return cls(
            vocab_size=vocab,
            num_hidden_layers=layers,
            hidden_size=hidden,
            hc_count=hc_count,
            hc_low_rank=hc_low_rank,
            num_key_heads=key_heads,
            num_value_heads=value_heads,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            conv_kernel_size=conv_kernel,
            epsilon=epsilon,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            rotary_dim=int(rotary_dim),
            rope_theta=rope_theta,
            layer_types=kinds,
            num_experts=_positive_int(text, "num_experts"),
            num_experts_per_tok=_positive_int(text, "num_experts_per_tok"),
            moe_intermediate_size=_positive_int(text, "moe_intermediate_size"),
            shared_expert_intermediate_size=_positive_int(text, "shared_expert_intermediate_size"),
            shared_expert_gated=bool(text.get("shared_expert_gated", True)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            padding_idx=None,
            linear_output_gate=str(text.get("linear_output_gate", "sigmoid")),
            linear_qk_norm_mode=str(text.get("linear_qk_norm_mode", "add")),
            linear_qk_norm_epsilon=float(text.get("linear_qk_norm_epsilon", 1e-6)),
            ple_layers=ple_layers,
            ple_embed_dim=ple_embed_dim,
            ple_ngram_size=ple_ngram_size,
            ple_conv_kernel=ple_conv_kernel,
            indexer_budget=indexer_budget,
        )

    def weight_shapes(self, kind: str, *, has_ple: bool = False) -> dict[str, tuple[int, ...]]:
        h = self.hidden_size
        hc = self.hc_count
        hcw = self.hc_width
        lr = self.hc_low_rank
        e = self.num_experts
        f = self.moe_intermediate_size
        fs = self.shared_expert_intermediate_size
        result: dict[str, tuple[int, ...]] = {
            "hc_attn.hc_norm.weight": (hcw,),
            "hc_attn.input_mix_weight_down.weight": (lr, hcw),
            "hc_attn.block_inject_weight.weight": (hc, hcw),
            "hc_attn.input_mix_weight_up.weight": (hcw, lr),
            "hc_ffn.hc_norm.weight": (hcw,),
            "hc_ffn.input_mix_weight_down.weight": (lr, hcw),
            "hc_ffn.block_inject_weight.weight": (hc, hcw),
            "hc_ffn.input_mix_weight_up.weight": (hcw, lr),
            "mlp.gate.weight": (e, h),
            "mlp.experts.gate_proj": (e, f, h),
            "mlp.experts.up_proj": (e, f, h),
            "mlp.experts.down_proj": (e, h, f),
            "mlp.shared_expert.gate_proj.weight": (fs, h),
            "mlp.shared_expert.up_proj.weight": (fs, h),
            "mlp.shared_expert.down_proj.weight": (h, fs),
        }
        if self.shared_expert_gated:
            result["mlp.shared_expert_gate.weight"] = (h,)
        if has_ple:
            result.update({
                "ple.key_proj.weight": (hcw, self.ple_embed_dim),
                "ple.value_proj.weight": (h, self.ple_embed_dim),
                "ple.norm_key.weight": (hcw,),
                "ple.norm_query.weight": (hcw,),
                "ple.norm_conv.weight": (hcw,),
                "ple.conv1d.weight": (hcw, 1, self.ple_expanded_kernel),
            })
        if kind == "linear_attention":
            result.update({
                "linear_attn.in_proj_qkv.weight": (self.conv_dim, h),
                "linear_attn.in_proj_z.weight": (self.value_dim, h),
                "linear_attn.in_proj_b.weight": (self.num_value_heads, h),
                "linear_attn.in_proj_a.weight": (self.num_value_heads, h),
                "linear_attn.conv1d.weight": (self.conv_dim, 1, self.conv_kernel_size),
                "linear_attn.A_log": (self.num_value_heads,),
                "linear_attn.dt_bias": (self.num_value_heads,),
                "linear_attn.norm.weight": (self.value_head_dim,),
                "linear_attn.out_proj.weight": (h, self.value_dim),
            })
        else:
            result.update({
                "self_attn.q_proj.weight": (2 * self.query_size, h),
                "self_attn.k_proj.weight": (self.kv_size, h),
                "self_attn.v_proj.weight": (self.kv_size, h),
                "self_attn.q_norm.weight": (self.head_dim,),
                "self_attn.k_norm.weight": (self.head_dim,),
                "self_attn.o_proj.weight": (h, self.query_size),
            })
        return result
