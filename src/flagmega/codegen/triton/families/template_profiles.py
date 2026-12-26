# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared templates for implementation IDs with identical source structure."""


ROUTED_JIT_BINDINGS = frozenset(
    {
        ("routed_experts_combine", "ordered_fp32_v1"),
        ("routed_experts_gather", "mapped_simt_v1"),
        ("routed_experts_nvfp4_down", "nvfp4_simt_v1"),
        ("routed_experts_nvfp4_gate_up", "nvfp4_simt_v1"),
    }
)

_SHARED_TEMPLATES = {
    ("block_scaled_fp4_matmul", "local", None, None): "kernels/_shared/static_projection.py.jinja",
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
    if key in ROUTED_JIT_BINDINGS and (platform, architecture) == ("nvidia", "sm120"):
        return "kernels/moe/routed_experts/native.py.jinja"
    return _SHARED_TEMPLATES.get((*key, platform, architecture)) or _SHARED_TEMPLATES.get((*key, None, None))
