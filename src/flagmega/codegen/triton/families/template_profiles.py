# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared templates for implementation IDs with identical source structure."""

from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1.projection import FAMILIES, VARIANT

IQ4_JIT_PREFIX = "flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1"
IQ4_JIT_BINDINGS = {
    **{
        (family, VARIANT): ("common", "q8_prepare" if family == "q8_1_prepare" else "dp4a_m1", None)
        for family in FAMILIES
    },
    ("iq4_q8_glu", "iq4_q8_glu_wpr_m_v1"): ("glu_wpr", "iq4_q8_glu_wpr_m", "_iq4_q8_glu_wpr_m"),
    ("iq4_q8_glu", "iq4_q8_glu_wpr_v1"): ("glu_wpr", "iq4_q8_glu_wpr", "_iq4_q8_glu_wpr"),
    ("iq4_q8_interleaved", "warp_row_m_v1"): (None, None, None),
    ("iq4_q8_interleaved", "warp_row_v1"): ("warp_row", "iq4_q8_gemv_warp_row", "_iq4_q8_gemv_warp_row"),
    ("iq4_q8_projection", "lm_head_warp_row_m_v1"): ("lm_head", None, None),
    ("iq4_q8_projection", "lm_head_warp_row_v1"): ("lm_head", "iq4_q8_lm_head_warp_row", "_lm_head_warp_row"),
    ("iq4_q8_projection", "sm120_mlp_down_m6_v1"): ("mlp_down", None, "_sm120_mlp_down_m6_v1"),
    ("iq4_q8_projection", "sm120_mlp_down_v1"): ("mlp_down", None, "_sm120_mlp_down"),
    ("iq4_q8_projection", "warp_row_m_v1"): (None, None, None),
    ("iq4_q8_projection", "warp_row_v1"): ("warp_row", "iq4_q8_gemv_warp_row", "_iq4_q8_gemv_warp_row"),
    ("q8_1_prepare", "q8_prepare_w8_v1"): ("glu_wpr", "q8_prepare_w8", "_q8_prepare_w8"),
    ("q8_1_prepare", "sm120_q8_prepare_m6_v1"): ("mlp_down", "q8_prepare_mlp_down", "_sm120_q8_prepare_m6_v1"),
    ("q8_1_prepare", "sm120_q8_prepare_v1"): ("mlp_down", "q8_prepare_mlp_down", "_sm120_q8_prepare"),
    ("q8_1_prepare", "warp_row_m_v1"): (None, None, None),
    ("q8_1_prepare", "warp_row_v1"): ("warp_row", "q8_prepare_warp_row", "_q8_prepare_warp_row"),
}

ROUTED_JIT_BINDINGS = frozenset(
    {
        ("routed_experts_combine", "ordered_fp32_v1"),
        ("routed_experts_down", "dp4a_q8_v1"),
        ("routed_experts_gate_up", "dp4a_q8_v1"),
        ("routed_experts_gather", "mapped_simt_v1"),
        ("routed_experts_hidden_q8", "cuda_q8_v1"),
        ("routed_experts_nvfp4_down", "nvfp4_simt_v1"),
        ("routed_experts_nvfp4_gate_up", "nvfp4_simt_v1"),
        ("routed_experts_swiglu_q8", "cuda_q8_v1"),
    }
)

_SHARED_TEMPLATES = {
    ("block_scaled_fp4_matmul", "local", None, None): "kernels/_shared/static_projection.py.jinja",
    (
        "gather_reduce_qkv_rope_with_cache",
        "decode_local",
        None,
        None,
    ): "kernels/attention/gather_reduce_qkv_rope_with_cache/decode.py.jinja",
    ("pack", "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja",
    ("pad", "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja",
    ("permute", "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja",
    ("qkv_rope_with_cache", "decode_local", None, None): "kernels/attention/qkv_rope_with_cache/decode.py.jinja",
    ("qsa_indexer", "bi_v150_prefill", "iluvatar", "bi_v150"): "kernels/attention/qsa_indexer/decode.py.jinja",
    ("qsa_indexer", "decode_phased", None, None): "kernels/attention/qsa_indexer/decode.py.jinja",
    ("qsa_indexer", "sm120_prefill", "nvidia", "sm120"): "kernels/attention/qsa_indexer/decode.py.jinja",
    ("rms_norm_rope", "bi_v150_prefill", "iluvatar", "bi_v150"): "kernels/attention/rms_norm_rope/decode.py.jinja",
    ("rms_norm_rope", "sm120_prefill", "nvidia", "sm120"): "kernels/attention/rms_norm_rope/decode.py.jinja",
    (
        "rotary_embedding",
        "bi_v150_prefill",
        "iluvatar",
        "bi_v150",
    ): "kernels/attention/rotary_embedding/decode.py.jinja",
    ("rotary_embedding", "sm120_prefill", "nvidia", "sm120"): "kernels/attention/rotary_embedding/decode.py.jinja",
    ("slice", "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja",
    ("spatial_upsample", "sm120_vectorized", "nvidia", "sm120"): "kernels/tensor/spatial_upsample/local.py.jinja",
    ("unpack", "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja",
    (
        "update_paged_attention_kv_cache",
        "decode_local",
        None,
        None,
    ): "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
    (
        "update_paged_attention_kv_cache_pair",
        "decode",
        None,
        None,
    ): "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
    (
        "update_paged_attention_kv_cache_pair",
        "decode_local",
        None,
        None,
    ): "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
    (
        "update_paged_attention_kv_cache_pair",
        "sm120_prefill",
        "nvidia",
        "sm120",
    ): "kernels/attention/update_paged_attention_kv_cache/platforms/nvidia/sm120/prefill.py.jinja",
}


def shared_template(family, variant, platform, architecture):
    key = (family, variant)
    if key in IQ4_JIT_BINDINGS and (not variant.startswith("sm120_") or architecture == "sm120"):
        return "kernels/_shared/iq4_xs_q8_1_decode.py.jinja"
    if key in ROUTED_JIT_BINDINGS and (platform, architecture) == ("nvidia", "sm120"):
        return "kernels/moe/routed_experts/native.py.jinja"
    return _SHARED_TEMPLATES.get((*key, platform, architecture)) or _SHARED_TEMPLATES.get((*key, None, None))
