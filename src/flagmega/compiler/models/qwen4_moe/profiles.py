# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Projection packing policies and numerical acceptance contracts."""

from __future__ import annotations

from flagmega.ir import DType


def _pack_projection(name, value_type, *, int8_only):
    return (value_type.rank == 2 and value_type.dtype == DType.BFLOAT16
            and name.endswith(".weight") and name not in {
                "mlp.gate.weight", "mlp.shared_expert_gate.weight",
            } and (int8_only or name not in {"linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"}))


NVFP4_DENSE_POLICIES = ("outputs", "attention", "attention_hc", "attention_hc_all", "all")


_INT8_ATTENTION_GROUPS = {
    "linear_attention": ("linear_attn.in_proj_qkvz.weight", (
        "linear_attn.in_proj_qkv.weight", "linear_attn.in_proj_z.weight",
    )),
    "full_attention": ("self_attn.qkv_index_proj.weight", (
        "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
        "self_attn.indexer.index_qk_proj.weight",
    )),
}


_INT8_SHARED_GROUP = ("mlp.shared_expert.gate_up_proj.weight", (
    "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
))


_INT8_QKVZBA_GROUP = ("linear_attn.in_proj_qkvzba.weight", (
    *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    "linear_attn.in_proj_b.weight", "linear_attn.in_proj_a.weight",
))


_DENSE_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight",
    _INT8_QKVZBA_GROUP[0], *_INT8_QKVZBA_GROUP[1],
    _INT8_ATTENTION_GROUPS["full_attention"][0], *_INT8_ATTENTION_GROUPS["full_attention"][1],
))


# The SM120 decode state uses 160 MiB for GDN and both paged caches.
# Leave another 64 MiB for the CUDA modules, allocator and output buffers.
_HYBRID_Q6K_DECODE_RESERVE_MIB = 224


NUMERICAL_ACCEPTANCE = {
    "policy": "exact_or_spec_tolerance",
    "artifact_verify_required": True,
    "baseline_artifact": ".local/artifacts/baseline",
    "baseline_manifest_sha256": "5f238cb303e81fba528ad023b933e55ead093f3687fd6c5d25954692216fcb5f",
    "perplexity": {
        "protocol": "teacher-forced next-token cross-entropy",
        "prompt_lengths": [32, 128, 1024],
        "target_tokens": 1181,
        "max_aggregate_rel_increase": 0.01,
        "max_prompt_rel_increase": 0.02,
    },
    "first_token_greedy_agreement": {"prompt_lengths": [32, 128, 1024, 2048], "required_matches": 4},
    "wave1_first_token_logits": {
        # The hybrid Q6_K/Q8 profile packs dense projections in Q6_K, HC weights in block-32 hc8,
        # and PLE, token embeddings, and lm_head in block-32 Q8_0. Across all 248,320 logits, it
        # achieves >=0.95 FP32 cosine with exact top-1 agreement and +0.11% aggregate PPL delta
        # versus the pinned BF16-dense/FP8-PLE baseline.
        "prompt_length": 128,
        "reference_precision": "bf16_dense_fp8_ple_bf16_embed",
        "min_fp32_cosine": 0.95,
        "top1_agreement_required": True,
        "required_when_present": True,
    },
    "eager_vs_two_phase_graph": {"prompt_length": 128, "exact_token_ids": 64},
    "finite_fp32_self_argmax": {"prompt_lengths": [32, 128, 1024, 2048], "steps": 3484},
    "cross_engine_trajectory": (
        "Different engines use batched prefill or host-side execution for cold experts, whereas FlagMega "
        "uses a sequential token scan and GPU Triton-TLE for mapped cold experts. Rounding and "
        "accumulation differences can change a near-tied argmax, and each subsequent greedy step "
        "conditions on that choice. First-token agreement and logit cosine use fixed FlagMega references, "
        "and teacher-forced perplexity measures next-token likelihood on identical inputs. "
        "See docs/design/05-numerics-and-gates.md#what-to-compare."
    ),
}


_HYBRID_QKV_GROUP = ("self_attn.qkv_proj.weight", _INT8_ATTENTION_GROUPS["full_attention"][1][:-1])


_HYBRID_BA_GROUP = ("linear_attn.in_proj_ba.weight", _INT8_QKVZBA_GROUP[1][-2:])


_HYBRID_Q6_K_PROJECTIONS = frozenset((
    "linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight",
    _INT8_ATTENTION_GROUPS["linear_attention"][0], *_INT8_ATTENTION_GROUPS["linear_attention"][1],
    _HYBRID_QKV_GROUP[0], *_HYBRID_QKV_GROUP[1],
    _INT8_SHARED_GROUP[0], *_INT8_SHARED_GROUP[1],
))


_HYBRID_BF16_PROJECTIONS = frozenset((
    "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight", "self_attn.indexer.index_qk_proj.weight",
    "ple.key_proj.weight", "ple.value_proj.weight", "mlp.shared_expert_gate.weight", _HYBRID_BA_GROUP[0],
))


_INT8_HC_GROUPS = tuple(
    (f"{site}.input_mix_weight_down_inject.weight", (
        f"{site}.input_mix_weight_down.weight", f"{site}.block_inject_weight.weight",
    ))
    for site in ("attn_hyper_connection", "mlp_hyper_connection")
)


QWEN4_BUCKETS = (
    ("decode", 1, 1),
    ("prefill", 2, 2048),
)
