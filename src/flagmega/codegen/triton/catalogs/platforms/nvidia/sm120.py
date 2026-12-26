# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 Triton implementations and native decode preferences."""

from dataclasses import replace

from flagmega.abi.programs.shared_pipeline import bound_transfer_pipeline_to_shared_memory


def sm120_catalog(base, capability):
    from flagmega.codegen.triton.candidates.attention.gqa_decode_attn import (
        SM120_GQA_DECODE_IMPLEMENTATION,
        SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.candidates.moe.fp32_router_logits import (
        SM120_IMPLEMENTATION,
        SM120_MMA,
        SM120_WARP_FMA,
    )
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import SM120_HC8_MMA, SM120_Q6_K_MMA
    from flagmega.codegen.triton.catalogs.recurrent.gdn import gdn_sm120_implementations
    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import implementations as projections
    from flagmega.codegen.triton.implementation import TritonImplementation
    from flagmega.codegen.triton.renderers.moe.routed import implementations
    from flagmega.codegen.triton.renderers.sampling.platforms.nvidia.sm120.greedy_sample import (
        IMPLEMENTATION as GREEDY_SAMPLE,
    )

    bounded = tuple(bound_transfer_pipeline_to_shared_memory(value, capability)
        for value in (*base.implementations, *implementations(), SM120_IMPLEMENTATION))
    bounded = tuple(
        replace(value, parameters={**value.parameters, "elements_per_program": 1024})
        if value.id == "tir.embedding.decode" else
        replace(value, parameters={**value.parameters, "shared_memory_bytes": capability.max_shared_memory_bytes})
        if value.family == "dsa_paged_attention" and value.variant == "gqa_split_kv" else value
        for value in bounded
    )
    int8_projection = TritonImplementation(
        "tir.block_fp8.sm120_int8", "block_fp8", "simt",
        {"tile_n": 16, "int8_chunk_k": 512, "int8_shape_tuning": True, "hc_epilogue_fusion": True},
        {"weight_storage": "int8"}, facts={"required_codegen_backend": "triton"},
    )
    int8_reuse = replace(
        int8_projection, id="tir.block_fp8.sm120_int8_reuse",
        parameters={**int8_projection.parameters, "int8_reuse_rows": True},
    )
    nvfp4_projection = TritonImplementation(
        "tir.block_fp8.sm120_nvfp4", "block_fp8", "simt", {"tile_n": 4, "nvfp4_gemv": True},
        {"weight_storage": "nvfp4"}, facts={"required_codegen_backend": "triton"},
    )
    bounded += (int8_projection, int8_reuse, nvfp4_projection,
                SM120_HC8_MMA, SM120_MMA, SM120_WARP_FMA)
    gdn = tuple(gdn_sm120_implementations())
    prefill = tuple(
        TritonImplementation(
            f"tir.{family}.{variant}", family, variant, {"num_warps": warps, **parameters},
            {"mode": "prefill", "prefill_op": operation}, facts={
                "required_codegen_backend": "triton", "internal_grid_barriers": 0, "independent_prefill": True,
            },
        )
        for family, operation, variant, warps, parameters in (
            ("gdn_convolution", "nn.gdn_convolution", "sm120_prefill", 4, {"tile_channels": 64}),
            ("rotary_embedding", "nn.rotary_embedding", "sm120_prefill", 4, {"elements_per_program": 128}),
            ("rms_norm_rope", "nn.rms_norm_rope", "sm120_prefill", 4, {}),
            ("update_paged_attention_kv_cache", "nn.update_paged_attention_kv_cache", "sm120_prefill", 4,
             {"elements_per_program": 256}),
            ("update_paged_attention_kv_cache_pair", "nn.update_paged_attention_kv_cache_pair", "sm120_prefill", 4,
             {"elements_per_program": 256}),
            ("qsa_indexer", "nn.qsa_indexer", "sm120_prefill", 8, {"groups_per_tile": 2}),
            ("dsa_paged_attention", "nn.dsa_paged_attention_gated", "sm120_paged_flash", 8, {"num_stages": 1}),
        )
    )
    return replace(
        base, name="nvidia-sm120", _cost_model_preferences=None,
        preferences={
            **base.preferences,
            "gdn_convolution": (gdn[0].id, *base.preferences["gdn_convolution"]),
            "greedy_sample": (GREEDY_SAMPLE.id, *base.preferences["greedy_sample"]),
        },
        implementations=(*bounded, *projections(),
                         *gdn, SM120_GQA_DECODE_IMPLEMENTATION, SM120_GQA_DECODE_MULTIROW_IMPLEMENTATION,
                         GREEDY_SAMPLE, SM120_Q6_K_MMA, *prefill),
    )
