# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared templates for implementation IDs with identical source structure."""

from flagmega.codegen.triton.synthesizer import TemplateRecipe

_ROTARY = "kernels/attention/rotary_embedding/decode.py.jinja"
_SM120_NVFP4 = "kernels/matmul/quantized_matmul/platforms/nvidia/sm120/nvfp4_mma.py.jinja"

_SHARED_TEMPLATES = {
    ("gather_rows", "local", None, None): "kernels/tensor/gather/local.py.jinja",
    ("layer_norm", "local", None, None): "kernels/norm/rms_norm/local.py.jinja",
    ("quantized_matmul", "sm120_nvfp4_mma_w4a4", "nvidia", "sm120"): _SM120_NVFP4,
    ("quantize_nvfp4", "sm120_dynamic", "nvidia", "sm120"): _SM120_NVFP4,
    ("sparse_index_select", "local", None, None): "families/templates/sparse_attention.py.jinja",
    **{(family, "local", None, None): "families/templates/moe.py.jinja"
       for family in ("grouped_matmul", "moe_route", "moe_combine")},
    ("block_scaled_fp4_matmul", "local", None, None): "kernels/_shared/static_projection.py.jinja",
    **{(family, "local", None, None): "kernels/tensor/tensor_transform/local.py.jinja"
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
    return _SHARED_TEMPLATES.get((*key, platform, architecture)) or _SHARED_TEMPLATES.get((*key, None, None))


def template_recipes() -> dict[str, TemplateRecipe]:
    """Map implementation paths to their family and schedule parameters."""
    dense = "kernels/matmul/dense_matmul/platforms"
    sm90 = f"{dense}/nvidia/sm90"
    bi_v150 = f"{dense}/iluvatar/bi_v150"
    return {
        **{f"{sm90}/{variant}.py.jinja": TemplateRecipe(
            f"{sm90}/packed_mma.py.jinja", {"packed_mma_variant": variant},
        ) for variant in ("packed_k_major_mma", "packed_k_major_mma_accumulator", "packed_k_major_mma_prefetch")},
        **{f"{bi_v150}/{variant}.py.jinja": TemplateRecipe(
            f"{bi_v150}/sme_gemv.py.jinja", {"gemv_family_variant": variant},
        ) for variant in ("packed_k_major_gemv", "split_k_n_packed_k_major_gemv")},
        "kernels/attention/rope/local.py.jinja": TemplateRecipe(
            "kernels/attention/rotary_positions/local.py.jinja", {},
        ),
        "kernels/sampling/greedy_sample/platforms/nvidia/sm120/two_pass.py.jinja": TemplateRecipe(
            "kernels/sampling/greedy_sample/distributed_argmax.py.jinja", {"sampling_two_pass": True},
        ),
    }
