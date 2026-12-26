# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA SM90 Triton catalog."""

from dataclasses import replace
from functools import lru_cache

from flagmega.codegen.triton.catalogs.platforms.nvidia.common import _ordinary_portable_model


@lru_cache(maxsize=2)
def _sm90_implementation_model(*, hopper_decode=True):
    from flagmega.codegen.triton.candidates.moe.routed_bank_gate_up import SM90_IMPLEMENTATIONS as ROUTED_GATE_UP
    from flagmega.codegen.triton.catalogs.attention.dsa_paged_attention import SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE
    from flagmega.codegen.triton.catalogs.matmul.split_n_gemv import (
        split_n_fp32_gemv_implementations,
        staged_routing_warp_implementations,
    )
    from flagmega.codegen.triton.catalogs.moe.routed_bank_down import ROUTED_BANK_DOWN
    from flagmega.codegen.triton.catalogs.moe.sparse_experts_ordered import ordered_sparse_experts_implementations
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import (
        Q5_K_DP4A,
        Q5_K_DP4A_ROW4,
        Q5_K_DP4A_V3,
        Q5_K_DP4A_V4,
        Q5_K_DP4A_WARP,
        Q6_K_DP4A,
        iq4_xs_dp4a_implementations,
        iq4_xs_row_task_implementations,
    )
    from flagmega.codegen.triton.catalogs.quantized.swiglu_block_scaled_matmul import SWIGLU_IMPLEMENTATIONS
    from flagmega.codegen.triton.catalogs.recurrent.delta_rule import resident_delta_rule_implementations
    from flagmega.codegen.triton.catalogs.recurrent.gdn import (
        SM90_DIRECT_IMPLEMENTATIONS,
        SM90_PHASED_IMPLEMENTATIONS,
        SM90_WHOLE_HEAD_IMPLEMENTATIONS,
    )
    from flagmega.codegen.triton.catalogs.residual.gated_residual_inject import (
        INJECT_IMPLEMENTATIONS,
        PRECOMPUTED_IMPLEMENTATION,
    )
    from flagmega.codegen.triton.families.matmul import (
        ordered_mma_glu_implementations,
    )
    base = _ordinary_portable_model()
    # These GEMV tiles fit an eight-warp consumer. Requiring sixteen warps
    # enlarges every consumer in a persistent pipeline, where fixed device
    # calls prevent register redistribution to its state-heavy stages.
    eight_warp_gemv = {
        "tir.dense_matmul.split_k_n_packed_k_major_gemv_tn64",
        "tir.qkv_parallel_linear.packed_fused_gemv_tn256",
    }
    implementations = tuple(
        replace(value, facts={**value.facts, "ordered_mma_accumulation": True})
        if value.id == "tir.dense_matmul.packed_k_major_mma" else
        replace(value, parameters={**value.parameters, "bounded_accurate_trig": True})
        if value.family == "rotary_embedding" else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8,
                                   "block_k": 128, "preserve_packed_layout": True})
        if value.family == "qkv_parallel_linear" and value.id in eight_warp_gemv else
        replace(value, parameters={**value.parameters, "compute_num_warps": 8})
        if value.id in eight_warp_gemv else value
        for value in base.implementations
    )
    glu = ordered_mma_glu_implementations()
    recurrent = resident_delta_rule_implementations()
    experts = ordered_sparse_experts_implementations()
    split_n = split_n_fp32_gemv_implementations()
    routing = staged_routing_warp_implementations()
    local_routing = base.preferences.get("staged_routing", tuple(
        value.id for value in base.find("staged_routing", indexing="local")))
    preferences = {
        **base.preferences,
        "dsa_paged_attention": (SM90_DSA_GQA_SPLIT_KV.id, *base.preferences["dsa_paged_attention"]),
        "rms_norm_rope": (SM90_RMS_NORM_ROPE.id,),
        "greedy_sample": ("tir.greedy_sample.local_argmax", *base.preferences["greedy_sample"]),
        "dense_matmul": (
                         "tir.dense_matmul.split_n_gemv_tn1_bk1024_w4_ev",
                         "tir.dense_matmul.split_n_gemv_tn1_bk256_w4",
                         *base.preferences["dense_matmul"],
                         "tir.dense_matmul.packed_k_major_mma"),
        "staged_routing": (*(value.id for value in routing), *local_routing),
        "dense_matmul_glu": (*base.preferences["dense_matmul_glu"], *(value.id for value in glu)),
        "gdn_recurrent": (*(impl.id for impl in reversed(SM90_PHASED_IMPLEMENTATIONS)),
                          *(impl.id for impl in SM90_DIRECT_IMPLEMENTATIONS), *base.preferences["gdn_recurrent"]),
        "block_fp8": ("tir.block_fp8.mma", Q6_K_DP4A.id, *(impl.id for impl in Q5_K_DP4A_V4),
                      *(impl.id for impl in iq4_xs_row_task_implementations() if impl.family == "block_fp8"),
                      "tir.block_fp8.gguf_simt", "tir.block_fp8.simt"),
        "gated_block_fp8": (*(impl.id for impl in iq4_xs_dp4a_implementations()
                              if impl.family == "gated_block_fp8" and impl.parameters.get("iq4_round_to_even")),
                            "tir.gated_block_fp8.simt"),
        "interleaved_projection": (*(impl.id for impl in iq4_xs_row_task_implementations()
                                     if impl.family == "interleaved_projection"), "tir.interleaved_projection.simt"),
        "routed_bank_gate_up": tuple(impl.id for impl in sorted(
            ROUTED_GATE_UP, key=lambda impl: (not impl.parameters.get("v4"), not impl.parameters.get("v3"),
                                             impl.parameters.get("fp32_simt", False)))),
        "routed_bank_down": tuple(impl.id for impl in sorted(
            ROUTED_BANK_DOWN, key=lambda impl: (impl.variant not in ("simt_iq4_xs_v4", "dp4a_q5_k_v4"),
                                               not impl.parameters.get("pre_load"),
                                               impl.parameters.get("weight_cache") != 1))),
        "swiglu_block_scaled_matmul": tuple(impl.id for impl in reversed(SWIGLU_IMPLEMENTATIONS)),
        "gated_residual_inject": tuple(impl.id for impl in reversed(INJECT_IMPLEMENTATIONS)),
        "kda_input_projection": ("tir.kda_input_projection.wgmma_local",
                                 *tuple(value for value in base.preferences.get("kda_input_projection", ())
                                        if value != "tir.kda_input_projection.wgmma_local")),
        "partitioned_linear": ("tir.partitioned_linear.wgmma_local",
                               *tuple(value for value in base.preferences.get("partitioned_linear", ())
                                      if value != "tir.partitioned_linear.wgmma_local")),
        "hc_pre_collapse": ("tir.hc_pre_collapse.local_t256", "tir.hc_pre_collapse.local",
                            "tir.hc_pre_collapse.local_t1024"),
        **{value.family: (value.id, *base.preferences[value.family]) for value in recurrent},
        **{value.family: (*base.preferences.get(value.family, tuple(
            item.id for item in base.implementations if item.family == value.family)), value.id)
           for value in experts},
    }
    row_tasks = (
        Q5_K_DP4A, Q5_K_DP4A_ROW4, *Q5_K_DP4A_WARP, *Q5_K_DP4A_V3, *Q5_K_DP4A_V4,
        *iq4_xs_dp4a_implementations(), *iq4_xs_row_task_implementations(),
    )
    row_tasks = tuple(replace(impl, facts={
        **impl.facts, "default_maxnreg": 48 if impl.parameters.get("prequantize_q8_1") else 64,
    }) for impl in row_tasks)
    implementations = tuple(
        replace(impl, facts={**impl.facts, "default_maxnreg": 64})
        if impl.family == "block_fp8" and impl.variant == "simt" else impl
        for impl in implementations
    )
    return replace(base, name="nvidia-sm90-ordered/v1", implementations=(
        *implementations, *glu, *recurrent, *experts, *split_n, *routing, *row_tasks, Q6_K_DP4A,
        *SM90_WHOLE_HEAD_IMPLEMENTATIONS, *ROUTED_GATE_UP, *ROUTED_BANK_DOWN,
        *SWIGLU_IMPLEMENTATIONS, *INJECT_IMPLEMENTATIONS, PRECOMPUTED_IMPLEMENTATION,
        SM90_DSA_GQA_SPLIT_KV, SM90_RMS_NORM_ROPE,
    ), preferences=preferences, _cost_model_preferences=None)
