# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared templates for implementation IDs with identical source structure."""

from flagmega.codegen.triton.synthesizer import TemplateRecipe

_ROTARY = "kernels/attention/rotary_embedding/decode.py.jinja"
_NVIDIA_DP4A = "kernels/matmul/quantized_matmul/platforms/nvidia/dp4a.py.jinja"
_SM120_NVFP4 = "kernels/matmul/quantized_matmul/platforms/nvidia/sm120/nvfp4_mma.py.jinja"
_SM120_CONTIGUOUS = "kernels/matmul/dense_matmul/platforms/nvidia/sm120/contiguous.py.jinja"

_SHARED_TEMPLATES = {
    ("conv2d", "portable", None, None): "kernels/elementwise/reduce_sum/portable.py.jinja",
    ("conv2d", "sm120_implicit_gemm", "nvidia", "sm120"): _SM120_CONTIGUOUS,
    ("gather_rows", "portable", None, None): "kernels/tensor/gather/portable.py.jinja",
    ("gated_residual_add", "portable", None, None): "kernels/norm/rms_norm/portable.py.jinja",
    ("gated_residual_norm", "portable", None, None): "kernels/norm/rms_norm/portable.py.jinja",
    ("layer_norm", "portable", None, None): "kernels/norm/rms_norm/portable.py.jinja",
    ("norm_rope", "portable", None, None): "kernels/attention/rotary_positions/portable.py.jinja",
    ("swiglu", "portable", None, None): "kernels/elementwise/reduce_sum/portable.py.jinja",
    ("quantized_matmul", "nvidia_dp4a_q8", "nvidia", None): _NVIDIA_DP4A,
    ("quantized_matmul", "nvidia_dp4a_q8_glu", "nvidia", None): _NVIDIA_DP4A,
    ("quantize_q8_1", "sm120_dynamic", "nvidia", "sm120"): _NVIDIA_DP4A,
    ("quantize_q8_1", "sm120_rms_norm_q8", "nvidia", "sm120"): _NVIDIA_DP4A,
    ("quantize_q8_1", "sm120_add_rms_norm_q8", "nvidia", "sm120"): _NVIDIA_DP4A,
    ("quantized_matmul", "sm120_nvfp4_mma_w4a4", "nvidia", "sm120"): _SM120_NVFP4,
    ("quantize_nvfp4", "sm120_dynamic", "nvidia", "sm120"): _SM120_NVFP4,
    ("sparse_index_select", "portable", None, None): "families/templates/sparse_attention.py.jinja",
    **{(family, "portable", None, None): "families/templates/moe.py.jinja"
       for family in ("grouped_matmul", "moe_route", "moe_combine")},
    ("block_scaled_fp4_matmul", "portable", None, None): "kernels/_shared/static_projection.py.jinja",
    **{(family, "portable", None, None): "kernels/tensor/tensor_transform/portable.py.jinja"
       for family in ("pad", "permute", "repack", "slice")},
    ("rotary_embedding", "bi_v150_prefill", "iluvatar", "bi_v150"): _ROTARY,
    ("rotary_embedding", "sm120_prefill", "nvidia", "sm120"): _ROTARY,
    (
        "update_paged_attention_kv_cache",
        "decode_local",
        None,
        None,
    ): "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
}


def shared_template(family, variant, platform, architecture):
    key = (family, variant)
    return (
        _SHARED_TEMPLATES.get((*key, platform, architecture))
        or _SHARED_TEMPLATES.get((*key, platform, None))
        or _SHARED_TEMPLATES.get((*key, None, None))
    )


def template_recipes() -> dict[str, TemplateRecipe]:
    """Map implementation paths to their family and schedule parameters."""
    from flagmega.codegen.triton.synthesizer import native_call_recipe

    dense = "kernels/matmul/dense_matmul/platforms"
    sm90 = f"{dense}/nvidia/sm90"
    bi_v150 = f"{dense}/iluvatar/bi_v150"
    return {
        f"{dense}/amd/split_k_n_packed_k_major_gemv.py.jinja": TemplateRecipe(
            "families/templates/gemv.py.jinja", {
                "gemv_variant": "split_k_n_packed_k_major_gemv", "gemv_label": "platform=amd",
                "dense_matmul_weight_k_hint": True, "dense_matmul_weight_prefetch": True,
            },
        ),
        **{f"{sm90}/{variant}.py.jinja": TemplateRecipe(
            f"{sm90}/packed_mma.py.jinja", {"packed_mma_variant": variant},
        ) for variant in ("packed_k_major_mma", "packed_k_major_mma_accumulator", "packed_k_major_mma_prefetch")},
        **{f"{bi_v150}/{variant}.py.jinja": TemplateRecipe(
            f"{bi_v150}/sme_gemv.py.jinja", {"gemv_family_variant": variant},
        ) for variant in ("packed_k_major_gemv", "split_k_n_packed_k_major_gemv")},
        "kernels/attention/rope/portable.py.jinja": TemplateRecipe(
            "kernels/attention/rotary_positions/portable.py.jinja", {},
        ),
        "kernels/attention/update_paged_attention_kv_cache/platforms/nvidia/sm120/verify_kv.py.jinja": (
            native_call_recipe(
                "update_paged_attention_kv_cache", "verify_kv", "nvidia.sm120.verify_state", "_verify_kv",
                prefix="arguments",
                header="update_paged_attention_kv_cache/verify_kv platform=nvidia architecture=sm120",
            )
        ),
        "kernels/sampling/greedy_sample/platforms/nvidia/sm120/two_pass.py.jinja": TemplateRecipe(
            "kernels/sampling/greedy_sample/distributed_argmax.py.jinja", {"sampling_two_pass": True},
        ),
    }
