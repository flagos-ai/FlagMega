# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Layout/task launch registry."""

from __future__ import annotations

from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_BYTE_EMBEDDING_TILE as ASCEND_BYTE_EMBEDDING_TILE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ASCEND_GDN_CORE_ROWS_PER_LINE as ASCEND_GDN_CORE_ROWS_PER_LINE,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_gdn_v_split_geometry as ascend_gdn_v_split_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_inline_f16_projection_geometry as ascend_inline_f16_projection_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_small_block_tile_n as ascend_small_block_tile_n,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_split_k_vocab_geometry as ascend_split_k_vocab_geometry,
)
from flagmega.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_wide_proj_geometry as ascend_wide_proj_geometry,
)
from flagmega.codegen.triton.layout.target_task_geometry import (
    _plan_ascend_gdn_convolution,
    _plan_ascend_hyper_inject,
    _plan_ascend_quantized,
    _plan_ascend_recurrent_or_embedding,
    _plan_ascend_tensor,
    _plan_native_quantized_gemv,
)
from flagmega.codegen.triton.layout.task_geometry import (
    _plan_amd_block_fp8_wmma,
    _plan_amd_routed_wmma,
    _plan_amd_split_wmma,
    _plan_compact_tensor,
    _plan_dense_warp_gemv,
    _plan_dsa_prefill_rows,
    _plan_dsa_split_kv,
    _plan_fixed_tensor,
    _plan_fp32_router_logits,
    _plan_gdn_prefill_tiles,
    _plan_gdn_whole_head,
    _plan_greedy_sample,
    _plan_hc_inject_norm_rows,
    _plan_hyper_inject_routed_rows,
    _plan_rms_norm_rope,
    _plan_sm120_projection,
    _plan_token_rows,
    _plan_weight_only_gemv,
)

_TASK_LAUNCH_PLANNERS = {
    "sm120_projection": (
        lambda self, request: self.facts.get("sm120_projection") is True,
        _plan_sm120_projection,
    ),
    "compact_tensor": (
        lambda self, request: self.facts.get("compact_tensor_tasks") is True,
        _plan_compact_tensor,
    ),
    "amd_block_fp8_wmma": (
        lambda self, request: self.family == "block_fp8" and bool(request.params.get("amd_q4_0x8_wmma")),
        _plan_amd_block_fp8_wmma,
    ),
    "fixed_tensor": (
        lambda self, request: self.family in {"elementwise", "slice"} and "fixed_tensor_tile" in request.params,
        _plan_fixed_tensor,
    ),
    "amd_routed_wmma": (
        lambda self, request: self.family in ("routed_bank_gate_up", "routed_bank_down")
        and bool(request.params.get("q4_wmma")),
        _plan_amd_routed_wmma,
    ),
    "dsa_prefill_rows": (
        lambda self, request: self.family == "dsa_paged_attention" and self.variant == "prefill_rows",
        _plan_dsa_prefill_rows,
    ),
    "amd_split_wmma": (
        lambda self, request: (self.family, self.variant) in (
            ("dense_matmul", "split_wmma"), ("hc_pre_collapse", "q4_wmma"),
        ),
        _plan_amd_split_wmma,
    ),
    "hc_inject_norm_rows": (
        lambda self, request: self.family == "hc_pre_norm" and self.variant == "inject_norm_rows",
        _plan_hc_inject_norm_rows,
    ),
    "hyper_inject_routed_rows": (
        lambda self, request: self.family == "hyper_inject" and self.variant == "routed_rows",
        _plan_hyper_inject_routed_rows,
    ),
    "group_routes": (
        lambda self, request: self.variant == "group_routes",
        lambda self, request: ((1, request.params["compute_num_warps"]), "rows"),
    ),
    "token_rows": (
        lambda self, request: self.variant in ("query_norm_rope", "gated_attention", "gate_dot"),
        _plan_token_rows,
    ),
    "gdn_prefill_tiles": (
        lambda self, request: self.family == "gdn_convolution" and self.variant == "prefill_tiles",
        _plan_gdn_prefill_tiles,
    ),
    "gdn_sequence_head": (
        lambda self, request: self.family == "gdn_recurrent" and self.facts.get("sequence_head_cta") is True,
        lambda self, request: (
            (int(request.semantic_attrs["num_value_heads"]), request.params["num_warps"]),
            "recurrent",
        ),
    ),
    "gdn_whole_head": (
        lambda self, request: self.family == "gdn_recurrent" and self.facts.get("whole_head_cta") is True,
        _plan_gdn_whole_head,
    ),
    "dense_warp_gemv": (
        lambda self, request: self.variant == "warp_gemv" and self.family == "dense_matmul",
        _plan_dense_warp_gemv,
    ),
    "phased_qsa": (
        lambda self, request: self.family == "qsa_indexer" and self.facts.get("phased_qsa"),
        lambda self, request: ((1, request.params["compute_num_warps"]), "qsa"),
    ),
    "greedy_sample": (
        lambda self, request: (
            self.family == "greedy_sample"
            and self.variant == "distributed_argmax"
            and request.params.get("single_owner")
        ),
        _plan_greedy_sample,
    ),
    "residual_inject": (
        lambda self, request: self.family == "gated_residual_inject" and "inject_ctas" in request.params,
        lambda self, request: ((request.params["inject_ctas"], request.params["compute_num_warps"]), "inject"),
    ),
    "rms_norm_rope": (
        lambda self, request: self.family == "rms_norm_rope",
        _plan_rms_norm_rope,
    ),
    "dsa_split_kv": (
        lambda self, request: self.family == "dsa_paged_attention" and self.variant == "gqa_split_kv",
        _plan_dsa_split_kv,
    ),
    "weight_only_gemv": (
        lambda self, request: self.family == "block_fp8"
        and (request.params.get("int8_chunk_k") or request.params.get("nvfp4_gemv")),
        _plan_weight_only_gemv,
    ),
    "fp32_router_logits": (
        lambda self, request: self.family == "fp32_router_logits" and self.variant == "row_k256_v1",
        _plan_fp32_router_logits,
    ),
    "q6_k_prepare": (
        lambda self, request: self.family == "q6_k_q8_1_prepare",
        lambda self, request: ((request.semantic_attrs["k"] // 128, request.params["num_warps"]), "q8_prepare"),
    ),
    "ascend_hyper_inject": (
        lambda self, request: self.family == "hyper_inject" and self.variant == "ascend_tiles",
        _plan_ascend_hyper_inject,
    ),
    "ascend_tensor": (
        lambda self, request: (
            getattr(request.capability, "package_profile", None) == "ascend-c220"
            and self.family in ("elementwise", "concat", "broadcast_to", "slice")
            and ("task_mapping" not in request.resolved_parameters)
        ),
        _plan_ascend_tensor,
    ),
    "ascend_quantized": (
        lambda self, request: (
            self.variant == "simt"
            and getattr(request.capability, "package_profile", None) == "ascend-c220"
            and (request.semantic_attrs.get("weight_encoding") in ("Q4_0", "Q8_0"))
            and (
                self.family
                in (
                    "block_fp8",
                    "gated_block_fp8",
                    "interleaved_projection",
                    "sparse_experts_gate_up",
                    "sparse_experts_down",
                )
            )
        ),
        _plan_ascend_quantized,
    ),
    "ascend_gdn_convolution": (
        lambda self, request: (
            self.family == "gdn_convolution"
            and self.variant == "contiguous"
            and (getattr(request.capability, "package_profile", None) == "ascend-c220")
        ),
        _plan_ascend_gdn_convolution,
    ),
    "ascend_recurrent_or_embedding": (
        lambda self, request: (
            self.family in ("gdn_recurrent", "embedding")
            and getattr(request.capability, "package_profile", None) == "ascend-c220"
        ),
        _plan_ascend_recurrent_or_embedding,
    ),
    "native_quantized_gemv": (
        lambda self, request: (
            self.variant == "simt" and self.family in ("block_fp8", "gated_block_fp8", "interleaved_projection")
        ),
        _plan_native_quantized_gemv,
    ),
}
