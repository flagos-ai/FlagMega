# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical operation categories for kernel template families."""

from collections.abc import Mapping
from types import MappingProxyType

OP_CATEGORIES: tuple[str, ...] = (
    "attention",
    "recurrent",
    "matmul",
    "quantized",
    "moe",
    "norm",
    "residual",
    "elementwise",
    "tensor",
    "embedding",
    "sampling",
    "distributed",
)
OP_CATEGORY_SET: frozenset[str] = frozenset(OP_CATEGORIES)

KERNEL_FAMILY_CATEGORIES: Mapping[str, str] = MappingProxyType({
    "dsa_indexer": "attention",
    "dsa_paged_attention": "attention",
    "gqa_decode_attn": "attention",
    "mla_projection": "attention",
    "qkv_rope_with_cache": "attention",
    "qsa_indexer": "attention",
    "norm_rope": "attention",
    "rms_norm_rope": "attention",
    "rope": "attention",
    "rotary_embedding": "attention",
    "rotary_positions": "attention",
    "ragged_kv_update": "attention",
    "ragged_paged_attention": "attention",
    "sdpa": "attention",
    "paged_sparse_index_select": "attention",
    "update_paged_attention_kv_cache": "attention",
    "update_paged_attention_kv_cache_pair": "attention",

    "dynamic_conv": "recurrent",
    "gdn_convolution": "recurrent",
    "depthwise_state_convolution": "recurrent",
    "gated_delta_net": "recurrent",
    "ragged_gdn_convolution": "recurrent",

    "conv2d": "matmul",
    "dense_matmul": "matmul",
    "quantized_matmul": "matmul",
    "symbolic_matmul": "matmul",
    "dense_matmul_glu": "matmul",
    "interleaved_projection": "matmul",
    "partitioned_linear": "matmul",
    "qkv_parallel_linear": "matmul",
    "split_k_dense_glu": "matmul",

    "block_fp8": "quantized",
    "gated_block_fp8": "quantized",
    "iq4_q8_glu": "quantized",
    "iq4_q8_interleaved": "quantized",
    "iq4_q8_projection": "quantized",
    "iq4_streaming_glu": "quantized",
    "iq4_streaming_interleaved": "quantized",
    "iq4_streaming_projection": "quantized",
    "matmul_glu": "quantized",
    "quantize_nvfp4": "quantized",
    "quantize_q8_1": "quantized",
    "partitioned_block_scaled_linear": "quantized",
    "swiglu_block_scaled_matmul": "quantized",

    "fp32_router_logits": "moe",
    "partitioned_sparse_experts_down": "moe",
    "quantized_moe_decode": "moe",
    "routed_bank_down": "moe",
    "routed_bank_gate_up": "moe",
    "routed_experts": "moe",
    "routed_experts_combine": "moe",
    "routed_experts_gather": "moe",
    "routed_experts_nvfp4_gate_up": "moe",
    "routed_experts_nvfp4_grouped": "moe",
    "routed_experts_nvfp4_down": "moe",
    "sparse_experts_dispatch": "moe",
    "sparse_experts_down": "moe",
    "sparse_experts_gate_up": "moe",
    "sparse_experts_weighted_sum": "moe",
    "staged_routing": "moe",

    "add_rms_norm_q8": "norm",
    "dual_rms_norm_q8": "norm",
    "gather_reduce_add_norm_stats": "norm",
    "gated_residual_add": "norm",
    "gated_residual_norm": "norm",
    "l2_normalization": "norm",
    "layer_norm": "norm",
    "norm_apply_q8": "norm",
    "rms_norm": "norm",


    "elementwise": "elementwise",
    "reduce_sum": "elementwise",
    "softmax": "elementwise",
    "swiglu": "elementwise",
    "top_k": "elementwise",

    "broadcast_to": "tensor",
    "concat": "tensor",
    "gather": "tensor",
    "gather_rows": "tensor",
    "repack": "tensor",
    "pad": "tensor",
    "slice": "tensor",
    "permute": "tensor",
    "tensor_transform": "tensor",

    "embedding": "embedding",

    "greedy_sample": "sampling",

    "distributed_boxing": "distributed",
})
