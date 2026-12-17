# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Import paths kept for saved IR checkpoints and generated Triton artifacts."""

from __future__ import annotations

import ast
import sys
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec, PathFinder
from importlib.util import module_from_spec
from types import MappingProxyType, ModuleType
from typing import Mapping

# These legacy module names also name callable package exports. Register the
# aliases when their packages finish loading so imports keep both APIs usable.
_SHADOWED_MODULE_RELOCATIONS = {
    "passes.functions": {"form_add_norm_stats": "add_norm_stats"},
    "passes.tir": {
        "bind_prim_function_buffers": "prim_function_buffers",
        "canonicalize_packed_qkv_weights": "packed_qkv_weights",
        "fuse_bank_qkv_weights": "bank_qkv_weights",
        "fuse_gather_reduce_add_norm_apply": "gather_reduce_add_norm_apply",
        "fuse_gather_reduce_norm_apply": "gather_reduce_norm_apply",
        "fuse_partial_rms_packed_dense_matmul_glu": "partial_rms_packed_dense_matmul_glu",
        "fuse_rms_packed_dense_glu": "rms_packed_dense_glu",
        "lower_transfer_pipeline_regions": "transfer_pipeline_regions",
        "lower_tuple_boxing": "tuple_boxing",
        "materialize_execution_functions": "execution_functions",
        "materialize_kernel_definitions": "kernel_definitions",
        "materialize_memory_synchronization": "memory_synchronization",
        "plan_function_memory": "function_memory",
    },
}

# Only reviewed one-to-one relocations may be used as publication proofs.
RELOCATED_MODULE_ALIASES: Mapping[str, str] = MappingProxyType({**{
    f"flagmega.{root}.{old}": f"flagmega.{root}.{new}"
    for root, relocations in (
        *_SHADOWED_MODULE_RELOCATIONS.items(),
        ("codegen.triton", {
            "amd_prefetch": "layout.amd_prefetch",
            "amd_uniform_parameters": "layout.amd_uniform_parameters",

            "block_fp8_cooperative_renderer": "renderers.quantized.block_fp8_cooperative_renderer",
            "block_fp8_geometry": "renderers.quantized.block_fp8_geometry",
            "broadcast_renderer": "renderers.tensor.broadcast_renderer",
            "candidates.add_norm_stats": "candidates.norm.add_norm_stats",
            "candidates.attention_primitives": "candidates.attention.attention_primitives",
            "candidates.delta_rule": "candidates.recurrent.delta_rule",
            "candidates.dense_matmul": "candidates.matmul.dense_matmul",
            "candidates.dense_matmul_glu": "candidates.matmul.dense_matmul_glu",
            "candidates.distributed_boxing": "candidates.distributed.distributed_boxing",
            "candidates.fp32_router_logits": "candidates.moe.fp32_router_logits",
            "candidates.gather_reduce_add_norm_apply": "candidates.norm.gather_reduce_add_norm_apply",
            "candidates.gather_reduce_norm_apply": "candidates.norm.gather_reduce_norm_apply",
            "candidates.gdn_head_cta": "candidates.recurrent.gdn_head_cta",
            "candidates.gdn_head_gates": "candidates.recurrent.gdn_head_gates",
            "candidates.gdn_sm120": "candidates.recurrent.gdn_sm120",
            "candidates.interleaved_projection": "candidates.matmul.interleaved_projection",
            "candidates.normalization": "candidates.norm.normalization",
            "candidates.packed_qkv": "candidates.matmul.packed_qkv",
            "candidates.paged_attention_split": "candidates.attention.paged_attention_split",
            "candidates.partial_rms_packed_dense_matmul_glu": "candidates.matmul.partial_rms_packed_dense_matmul_glu",
            "candidates.qkv_rope_with_cache": "candidates.attention.qkv_rope_with_cache",
            "candidates.reduction": "candidates.elementwise.reduction",
            "candidates.rms_packed_dense_matmul_glu": "candidates.matmul.rms_packed_dense_matmul_glu",
            "candidates.routed_bank_down": "candidates.moe.routed_bank_down",
            "candidates.routed_bank_gate_up": "candidates.moe.routed_bank_gate_up",
            "candidates.routing": "candidates.moe.staged_routing",
            "candidates.shared_expert_and_inject": "candidates.quantized.swiglu_block_scaled_matmul",
            "candidates.simple": "candidates.quantized.block_scaled",
            "candidates.sparse_experts": "candidates.moe.sparse_experts",
            "candidates.split_k_dense_glu": "candidates.matmul.split_k_dense_glu",
            "candidates.tensor_transform": "candidates.tensor.tensor_transform",
            "candidates.vectorized_add_norm_stats": "candidates.norm.vectorized_add_norm_stats",
            "concat_renderer": "renderers.tensor.concat_renderer",
            "continuous_iq4_stream": "renderers.quantized.continuous_iq4_stream",
            "cooperative_access": "layout.cooperative_access",
            "corex_readonly_layout": "layout.corex_readonly_layout",
            "delta_rule_block_renderer": "renderers.recurrent.delta_rule_block_renderer",
            "delta_rule_chunk_renderer": "renderers.recurrent.delta_rule_chunk_renderer",
            "delta_rule_decay_renderer": "renderers.recurrent.delta_rule_decay_renderer",
            "delta_rule_gates_renderer": "renderers.recurrent.delta_rule_gates_renderer",
            "delta_rule_implementations": "renderers.recurrent.delta_rule_implementations",
            "delta_rule_renderer": "renderers.recurrent.delta_rule_renderer",
            "dense_matmul_renderer": "renderers.matmul.dense_matmul_renderer",
            "descriptor_abi": "descriptors.descriptor_abi",
            "descriptors": "descriptors.descriptors",
            "fp32_router_logits_renderer": "renderers.moe.fp32_router_logits_renderer",
            "function_call": "programs.function_call",
            "function_programs": "programs.function_programs",
            "fusion": "layout.fusion",

            "gated_residual_inject_renderer": "renderers.residual.gated_residual_inject_renderer",
            "gdn_fused_q8_metadata": "candidates.recurrent.gdn_fused_q8",
            "gdn_head_gates": "renderers.recurrent.gdn_head_gates",

            "gqa_decode_attn_metadata": "candidates.attention.gqa_decode_attn",

            "greedy_sample_sm120": "renderers.sampling.greedy_sample_sm120",
            "grouped_coordinates": "layout.grouped_coordinates",
            "hc_pre_renderer": "renderers.residual.hc_pre_renderer",
            "hyper_inject_renderer": "renderers.residual.hyper_inject_renderer",
            "interleaved_projection_renderer": "renderers.matmul.interleaved_projection_renderer",

            "iq4_q8_four_rows_renderer": "renderers.quantized.iq4_q8_four_rows_renderer",

            "iq4_q8_glu_wpr_renderer": "renderers.quantized.iq4_q8_glu_wpr_renderer",

            "iq4_q8_lm_head_renderer": "renderers.quantized.iq4_q8_lm_head_renderer",

            "iq4_q8_mlp_down_renderer": "renderers.quantized.iq4_q8_mlp_down_renderer",
            "iq4_q8_occupancy_renderer": "renderers.quantized.iq4_q8_occupancy_renderer",

            "iq4_q8_persistent_renderer": "renderers.quantized.iq4_q8_persistent_renderer",
            "iq4_q8_pipeline_renderer": "renderers.quantized.iq4_q8_pipeline_renderer",
            "iq4_q8_renderer": "renderers.quantized.iq4_q8_renderer",
            "iq4_q8_sm120": "candidates.quantized.iq4_q8_sm120",
            "iq4_q8_transport_renderer": "renderers.quantized.iq4_q8_transport_renderer",

            "iq4_q8_warp_row_renderer": "renderers.quantized.iq4_q8_warp_row_renderer",
            "iq4_streaming_renderer": "renderers.quantized.iq4_streaming_renderer",

            "kda_input_projection_renderer": "renderers.recurrent.kda_input_projection_renderer",
            "kda_renderer": "renderers.recurrent.kda_renderer",
            "kernel_programs": "programs.kernel_programs",
            "kernels.distributed_boxing": "kernels.distributed.distributed_boxing",
            "kernels.distributed_boxing.reduction": "kernels.distributed.distributed_boxing.reduction",
            "kernels.gdn_recurrent": "kernels.recurrent.gdn_recurrent",

            "l2_normalization_renderer": "renderers.norm.l2_normalization_renderer",
            "loop_carry": "programs.loop_carry",
            "matmul_glu_cooperative_renderer": "renderers.quantized.matmul_glu_cooperative_renderer",
            "matmul_glu_geometry": "renderers.quantized.matmul_glu_geometry",
            "mhc_renderer": "renderers.residual.mhc_renderer",
            "microkernels.attention_primitives": "microkernels.attention.attention_primitives",
            "microkernels.gather_reduce_norm_apply": "microkernels.norm.gather_reduce_norm_apply",
            "microkernels.packed_qkv": "microkernels.matmul.packed_qkv",
            "microkernels.paged_attention_split": "microkernels.attention.paged_attention_split",
            "microkernels.qkv_rope_with_cache": "microkernels.attention.qkv_rope_with_cache",
            "mla_renderer": "renderers.attention.mla_renderer",

            "norm_q8_sm120_metadata": "candidates.norm.norm_q8_sm120",
            "nvidia_readonly_layout": "layout.nvidia_readonly_layout",
            "paged_attention_mesh": "renderers.attention.paged_attention_mesh",
            "partitioned_block_scaled_linear_renderer": "renderers.quantized.partitioned_block_scaled_linear_renderer",
            "partitioned_linear_renderer": "renderers.matmul.partitioned_linear_renderer",
            "physical_access": "layout.physical_access",
            "pipeline_geometry": "programs.pipeline_geometry",
            "pipeline_programs": "programs.pipeline_programs",
            "pipeline_source": "programs.pipeline_source",
            "program_sources": "programs.program_sources",
            "qkv_statistics_renderer": "renderers.attention.qkv_statistics_renderer",
            "reduce_sum_renderer": "renderers.elementwise.reduce_sum_renderer",
            "reduction_domain": "layout.reduction_domain",
            "renderers.attention": "renderers.attention.attention",
            "renderers.distributed": "renderers.distributed.boxing",
            "renderers.elementwise": "renderers.elementwise.elementwise",
            "renderers.gdn": "renderers.recurrent.gdn",
            "renderers.matmul": "renderers.matmul.matmul",
            "renderers.misc": "renderers.embedding.embedding",
            "renderers.norm": "renderers.norm.norm",
            "renderers.quantized": "renderers.quantized.quantized",
            "renderers.sparse_experts": "renderers.moe",

            "routed_bank_down_renderer": "renderers.moe.routed_bank_down_renderer",

            "routed_bank_gate_up_renderer": "renderers.moe.routed_bank_gate_up_renderer",
            "routing_renderer": "renderers.moe.routing_renderer",
            "row_transfer": "layout.row_transfer",
            "softmax_renderer": "renderers.elementwise.softmax_renderer",
            "sparse_experts.common": "renderers.moe.sparse_common",
            "sparse_experts.complete_k_gate_up": "renderers.moe.complete_k_gate_up",
            "sparse_experts.cooperative_gate_up": "renderers.moe.cooperative_gate_up",
            "sparse_experts.cooperative_geometry": "renderers.moe.cooperative_geometry",
            "sparse_experts.down": "renderers.moe.down",
            "sparse_experts.gate_up": "renderers.moe.gate_up",
            "sparse_experts.mma": "renderers.moe.mma",
            "sparse_experts.pipeline": "renderers.moe.pipeline",
            "sparse_experts.routed": "renderers.moe.routed",

            "sparse_experts.routes": "renderers.moe.routes",
            "split_k_dense_glu": "renderers.matmul.split_k_dense_glu",
            "structured_programs": "programs.structured_programs",

            "swiglu_block_scaled_matmul_renderer": "renderers.quantized.swiglu_block_scaled_matmul_renderer",
            "tensor_descriptor_planner": "descriptors.tensor_descriptor_planner",
            "tensor_transform_renderers": "renderers.tensor.tensor_transform_renderers",
            "top_k_renderer": "renderers.elementwise.top_k_renderer",
            "trace_config": "programs.trace_config",
            "vectorized_add_norm_stats_renderer": "renderers.norm.vectorized_add_norm_stats_renderer",
        }),
        ("ir.ops.nn", {
            "_attention_layout": "attention._attention_layout",
            "_gdn_attrs": "recurrent._gdn_attrs",
            "_mhc_contiguous_projection": "residual._mhc_contiguous_projection",
            "_mhc_ordered_projection": "residual._mhc_ordered_projection",
            "_mla_head_distribution": "attention._mla_head_distribution",
            "_norm": "norm._norm",
            "_rotary_distribution": "attention._rotary_distribution",
            "_sparse_experts": "moe._sparse_experts",
            "bind_norm_stats": "norm.bind_norm_stats",
            "delta_rule_block_update": "recurrent.delta_rule_block_update",
            "delta_rule_chunk_transfer": "recurrent.delta_rule_chunk_transfer",
            "delta_rule_coefficients": "recurrent.delta_rule_coefficients",
            "delta_rule_gates": "recurrent.delta_rule_gates",
            "delta_rule_log_prefix": "recurrent.delta_rule_log_prefix",
            "dense_matmul_glu": "matmul.dense_matmul_glu",
            "dsa_indexer": "attention.dsa_indexer",
            "dsa_paged_attention": "attention.dsa_paged_attention",
            "dsa_paged_attention_gated": "attention.dsa_paged_attention_gated",
            "embedding": "embedding.token_embedding",
            "fp32_router_logits": "moe.fp32_router_logits",
            "gated_block_scaled_matmul": "quantized.gated_block_scaled_matmul",
            "gated_delta_net": "recurrent.gated_delta_net",
            "gated_norm_apply": "norm.gated_norm_apply",
            "gated_residual_inject": "residual.gated_residual_inject",
            "gdn_convolution": "recurrent.gdn_convolution",
            "gdn_recurrent_core": "recurrent.gdn_recurrent_core",
            "gdn_state_slice": "recurrent.gdn_state_slice",
            "gqa_decode_attn": "attention.gqa_decode_attn",
            "greedy_sample": "sampling.greedy_sample",
            "hc_pre": "residual.hc_pre",
            "hyper_inject": "residual.hyper_inject",
            "interleaved_projection": "matmul.interleaved_projection",
            "kda": "recurrent.kda",
            "kda_gated_recurrent_core": "recurrent.kda_gated_recurrent_core",
            "kda_gated_step": "recurrent.kda_gated_step",
            "kda_input_projection": "recurrent.kda_input_projection",
            "l2_normalization": "norm.l2_normalization",
            "layer_norm": "norm.layer_norm",
            "matmul_glu": "quantized.matmul_glu",
            "mhc_post": "residual.mhc_post",
            "mhc_pre": "residual.mhc_pre",
            "mla_projection": "attention.mla_projection",
            "norm_apply": "norm.norm_apply",
            "norm_stats": "norm.norm_stats",
            "packed_dense_matmul_glu": "matmul.packed_dense_matmul_glu",
            "packed_matmul_glu": "quantized.packed_matmul_glu",
            "paged_attention": "attention.paged_attention",
            "partitioned_block_scaled_linear": "quantized.partitioned_block_scaled_linear",
            "partitioned_linear": "matmul.partitioned_linear",
            "partitioned_sparse_experts_down": "moe.partitioned_sparse_experts_down",
            "ple": "recurrent.ple",
            "qkv_parallel_linear": "matmul.qkv_parallel_linear",
            "qkv_rope_with_cache": "attention.qkv_rope_with_cache",
            "qsa_indexer": "attention.qsa_indexer",
            "requantize_block_scaled_fp8": "quantized.requantize_block_scaled_fp8",
            "rms_norm": "norm.rms_norm",
            "rms_norm_rope": "attention.rms_norm_rope",
            "rope": "attention.rope",
            "rotary_cache_table": "attention.rotary_cache_table",
            "rotary_embedding": "attention.rotary_embedding",
            "routed_bank_down": "moe.routed_bank_down",
            "routed_bank_gate_up": "moe.routed_bank_gate_up",
            "routed_experts": "moe.routed_experts",
            "softmax": "elementwise.softmax",
            "sparse_experts": "moe.sparse_experts",
            "sparse_experts_combine": "moe.sparse_experts_combine",
            "sparse_experts_dispatch": "moe.sparse_experts_dispatch",
            "sparse_experts_down": "moe.sparse_experts_down",
            "sparse_experts_gate_up": "moe.sparse_experts_gate_up",
            "staged_routing": "moe.staged_routing",
            "swiglu_block_scaled_matmul": "quantized.swiglu_block_scaled_matmul",
            "update_paged_attention_kv_cache": "attention.update_paged_attention_kv_cache",
            "update_paged_attention_kv_cache_pair": "attention.update_paged_attention_kv_cache_pair",
            "vectorized_rms_norm": "norm.vectorized_rms_norm",
        }),
        ("passes", {
            "form_dense_linear": "graph.matmul.form_dense_linear",
            "form_dense_routing": "graph.moe.form_dense_routing",
            "form_dsa_attention": "graph.attention.form_dsa_attention",
            "form_hc_pre": "graph.residual.form_hc_pre",
            "form_hyper_inject": "graph.residual.form_hyper_inject",
            "form_parallel_ple": "graph.recurrent.form_parallel_ple",
            "form_qkv_rope_with_cache": "graph.attention.form_qkv_rope_with_cache",
            "fuse_shared_expert_and_inject": "graph.residual.fuse_shared_expert_and_inject",
            "gated_delta_net": "graph.recurrent.gated_delta_net",
            "insert_iq4_q8_preparation": "graph.quantized.insert_iq4_q8_preparation",
            "interleaved_projection": "graph.matmul.interleaved_projection",
            "norm_stats": "graph.norm.norm_stats",
            "packed_qkv_combine": "graph.matmul.packed_qkv_combine",
            "routed_bank_down": "graph.moe.routed_bank_down",
            "routed_bank_gate_up": "graph.moe.routed_bank_gate_up",
        }),
    )
    for old, new in relocations.items()
},
    "flagmega.codegen.triton.portable_implementations": "flagmega.codegen.triton.catalogs.portable",
    "flagmega.targets.nvidia.ops": "flagmega.codegen.triton.catalogs",
    "flagmega.targets.nvidia.ops.attention": "flagmega.codegen.triton.catalogs.attention",
    "flagmega.targets.nvidia.ops.attention.dsa_paged_attention": "flagmega.codegen.triton.catalogs.attention.dsa_paged_attention",
    "flagmega.targets.nvidia.ops.attention.mla": "flagmega.codegen.triton.catalogs.attention.mla",
    "flagmega.targets.nvidia.ops.matmul": "flagmega.codegen.triton.catalogs.matmul",
    "flagmega.targets.nvidia.ops.matmul.dense_lhs_staging": "flagmega.codegen.triton.catalogs.matmul.dense_lhs_staging",
    "flagmega.targets.nvidia.ops.matmul.dense_matmul": "flagmega.codegen.triton.catalogs.matmul.dense_matmul",
    "flagmega.targets.nvidia.ops.matmul.packed_qkv": "flagmega.codegen.triton.catalogs.matmul.packed_qkv",
    "flagmega.targets.nvidia.ops.matmul.partitioned_linear": "flagmega.codegen.triton.catalogs.matmul.partitioned_linear",
    "flagmega.targets.nvidia.ops.matmul.sm90_pdl_gemv": "flagmega.codegen.triton.catalogs.matmul.sm90_pdl_gemv",
    "flagmega.targets.nvidia.ops.matmul.split_k_dense_glu": "flagmega.codegen.triton.catalogs.matmul.split_k_dense_glu",
    "flagmega.targets.nvidia.ops.matmul.split_n_gemv": "flagmega.codegen.triton.catalogs.matmul.split_n_gemv",
    "flagmega.targets.nvidia.ops.moe": "flagmega.codegen.triton.catalogs.moe",
    "flagmega.targets.nvidia.ops.moe.routed_bank_down": "flagmega.codegen.triton.catalogs.moe.routed_bank_down",
    "flagmega.targets.nvidia.ops.moe.sparse_experts": "flagmega.codegen.triton.catalogs.moe.sparse_experts",
    "flagmega.targets.nvidia.ops.moe.sparse_experts_ordered": "flagmega.codegen.triton.catalogs.moe.sparse_experts_ordered",
    "flagmega.targets.nvidia.ops.quantized": "flagmega.codegen.triton.catalogs.quantized",
    "flagmega.targets.nvidia.ops.quantized.block_fp8": "flagmega.codegen.triton.catalogs.quantized.block_fp8",
    "flagmega.targets.nvidia.ops.quantized.matmul_glu": "flagmega.codegen.triton.catalogs.quantized.matmul_glu",
    "flagmega.targets.nvidia.ops.quantized.partitioned_block_scaled_linear": "flagmega.codegen.triton.catalogs.quantized.partitioned_block_scaled_linear",
    "flagmega.targets.nvidia.ops.quantized.swiglu_block_scaled_matmul": "flagmega.codegen.triton.catalogs.quantized.swiglu_block_scaled_matmul",
    "flagmega.targets.nvidia.ops.recurrent": "flagmega.codegen.triton.catalogs.recurrent",
    "flagmega.targets.nvidia.ops.recurrent.delta_rule": "flagmega.codegen.triton.catalogs.recurrent.delta_rule",
    "flagmega.targets.nvidia.ops.recurrent.gdn": "flagmega.codegen.triton.catalogs.recurrent.gdn",
    "flagmega.targets.nvidia.ops.recurrent.kda_input_projection": "flagmega.codegen.triton.catalogs.recurrent.kda_input_projection",
    "flagmega.targets.nvidia.ops.residual": "flagmega.codegen.triton.catalogs.residual",
    "flagmega.targets.nvidia.ops.residual.gated_residual_inject": "flagmega.codegen.triton.catalogs.residual.gated_residual_inject",
    "flagmega.targets.nvidia.ops.residual.mhc": "flagmega.codegen.triton.catalogs.residual.mhc",
    "flagmega.targets.portable_triton_implementations": "flagmega.codegen.triton.catalogs.core",

    "flagmega.ir.decode_contract": "flagmega.targets.nvidia.sm90_pdl_policy",
    "flagmega.ir.ops.ftt": "flagmega.dialects.ftt.ops",
    "flagmega.ir.ops.ftt._matmul_promotion": "flagmega.dialects.ftt.ops._matmul_promotion",
    "flagmega.ir.ops.ftt._paged_attention_split": "flagmega.dialects.ftt.ops._paged_attention_split",
    "flagmega.ir.ops.ftt.add_norm_stats": "flagmega.dialects.ftt.ops.add_norm_stats",
    "flagmega.ir.ops.ftt.gather_reduce_add_norm_apply": "flagmega.dialects.ftt.ops.gather_reduce_add_norm_apply",
    "flagmega.ir.ops.ftt.gather_reduce_norm_apply": "flagmega.dialects.ftt.ops.gather_reduce_norm_apply",
    "flagmega.ir.ops.ftt.gather_reduce_qkv_rope_with_cache": "flagmega.dialects.ftt.ops.gather_reduce_qkv_rope_with_cache",
    "flagmega.ir.ops.ftt.matmul_norm_stats": "flagmega.dialects.ftt.ops.matmul_norm_stats",
    "flagmega.ir.ops.ftt.packed_matmul": "flagmega.dialects.ftt.ops.packed_matmul",
    "flagmega.ir.ops.ftt.packed_projection_argmax": "flagmega.dialects.ftt.ops.packed_projection_argmax",
    "flagmega.ir.ops.ftt.packed_qkv_cache_front": "flagmega.dialects.ftt.ops.packed_qkv_cache_front",
    "flagmega.ir.ops.ftt.packed_qkv_parallel_linear": "flagmega.dialects.ftt.ops.packed_qkv_parallel_linear",
    "flagmega.ir.ops.ftt.packed_qkv_parallel_linear_combine": "flagmega.dialects.ftt.ops.packed_qkv_parallel_linear_combine",
    "flagmega.ir.ops.ftt.paged_attention_combine": "flagmega.dialects.ftt.ops.paged_attention_combine",
    "flagmega.ir.ops.ftt.paged_attention_gated_combine": "flagmega.dialects.ftt.ops.paged_attention_gated_combine",
    "flagmega.ir.ops.ftt.paged_attention_partial": "flagmega.dialects.ftt.ops.paged_attention_partial",
    "flagmega.ir.ops.ftt.paged_attention_split": "flagmega.dialects.ftt.ops.paged_attention_split",
    "flagmega.ir.ops.ftt.partial_rms_packed_dense_matmul_glu": "flagmega.dialects.ftt.ops.partial_rms_packed_dense_matmul_glu",
    "flagmega.ir.ops.ftt.rms_packed_dense_matmul_glu": "flagmega.dialects.ftt.ops.rms_packed_dense_matmul_glu",
    "flagmega.ir.ops.ftt.sparse_experts": "flagmega.dialects.ftt.ops.sparse_experts",
    "flagmega.ir.ops.ftt.split_k_dense_glu": "flagmega.dialects.ftt.ops.split_k_dense_glu",
    "flagmega.ir.ops.ftt.vectorized_add_norm_stats": "flagmega.dialects.ftt.ops.vectorized_add_norm_stats",
    "flagmega.ir.ops.ftt.vectorized_cast": "flagmega.dialects.ftt.ops.vectorized_cast",
    "flagmega.ir.ops.ftt.vectorized_rope": "flagmega.dialects.ftt.ops.vectorized_rope",
    "flagmega.ir.ops.math._iq4_q8": "flagmega.dialects.quantized_hw.ops.iq4_q8_common",
    "flagmega.ir.ops.math._sm90_quantization": "flagmega.dialects.nvidia_sm90.ops.quantization",
    "flagmega.ir.ops.math.iq4_xs_q8_1_matmul": "flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_matmul",
    "flagmega.ir.ops.math.q6_k_q8_1_prepare": "flagmega.dialects.quantized_hw.ops.q6_k_q8_1_prepare",
    "flagmega.ir.ops.math.q8_1_prepare": "flagmega.dialects.quantized_hw.ops.q8_1_prepare",
    "flagmega.ir.ops.nn._dsa_indexer_state": "flagmega.ir.state_schemas.dsa_indexer",
    "flagmega.ir.ops.nn._gdn_state": "flagmega.ir.state_schemas.gdn",
    "flagmega.ir.ops.nn._kda_state": "flagmega.ir.state_schemas.kda",
    "flagmega.ir.ops.nn._paged_attention_state": "flagmega.ir.state_schemas.paged_attention",
    "flagmega.ir.ops.nn.add_rms_norm_q8_prepare": "flagmega.dialects.quantized_hw.ops.add_rms_norm_q8_prepare",
    "flagmega.ir.ops.nn.attention.sm90_pdl_frontend": "flagmega.dialects.nvidia_sm90.ops.sm90_pdl_frontend",
    "flagmega.ir.ops.nn.dual_rms_norm_q8_prepare": "flagmega.dialects.quantized_hw.ops.dual_rms_norm_q8_prepare",
    "flagmega.ir.ops.nn.gdn_fused_q8": "flagmega.dialects.quantized_hw.ops.gdn_fused_q8",
    "flagmega.ir.ops.nn.iq4_xs_q8_1_glu": "flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_glu",
    "flagmega.ir.ops.nn.iq4_xs_q8_1_interleaved_projection": "flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_interleaved_projection",
    "flagmega.ir.ops.nn.matmul.sm90_pdl_backend": "flagmega.dialects.nvidia_sm90.ops.sm90_pdl_backend",
    "flagmega.ir.ops.nn.norm_apply_q8_prepare": "flagmega.dialects.quantized_hw.ops.norm_apply_q8_prepare",
    "flagmega.ir.ops.nn.packed_qwen3_paged_attention": "flagmega.dialects.models.ops.packed_qwen3_paged_attention",
    "flagmega.ir.ops.nn.quantized.nvfp4": "flagmega.dialects.quantized_hw.ops.nvfp4",
    "flagmega.ir.ops.nn.qwen3_paged_attention": "flagmega.dialects.models.ops.qwen3_paged_attention",
    "flagmega.ir.ops.nn.qwen4_hc_pre": "flagmega.dialects.models.ops.qwen4_hc_pre",
    "flagmega.ir.ops.tensors.nvfp4_packing": "flagmega.dialects.quantized_hw.ops.nvfp4_packing",
    "flagmega.rules.ftt": "flagmega.dialects.ftt.rules",
    "flagmega.rules.ftt.decompose_paged_attention": "flagmega.dialects.ftt.rules.decompose_paged_attention",
    "flagmega.rules.ftt.fuse_gather_reduce_add_norm_apply": "flagmega.dialects.ftt.rules.fuse_gather_reduce_add_norm_apply",
    "flagmega.rules.ftt.fuse_gather_reduce_norm_apply": "flagmega.dialects.ftt.rules.fuse_gather_reduce_norm_apply",
    "flagmega.rules.ftt.fuse_gather_reduce_qkv_rope_with_cache": "flagmega.dialects.ftt.rules.fuse_gather_reduce_qkv_rope_with_cache",
    "flagmega.rules.ftt.fuse_packed_qkv_cache_front": "flagmega.dialects.ftt.rules.fuse_packed_qkv_cache_front",
    "flagmega.rules.ftt.lower_add_norm_stats": "flagmega.dialects.ftt.rules.lower_add_norm_stats",
    "flagmega.rules.ftt.packed_qkv_parallel_linear_combine": "flagmega.dialects.ftt.rules.packed_qkv_parallel_linear_combine",
    "flagmega.rules.ftt.packing": "flagmega.dialects.ftt.rules.packing",
    "flagmega.rules.ftt.vectorize": "flagmega.dialects.ftt.rules.vectorize",
    "flagmega.rules.ftt.vectorize.base": "flagmega.dialects.ftt.rules.vectorize.base",
    "flagmega.rules.ftt.vectorize.binary": "flagmega.dialects.ftt.rules.vectorize.binary",
    "flagmega.rules.ftt.vectorize.matmul": "flagmega.dialects.ftt.rules.vectorize.matmul",
    "flagmega.rules.ftt.vectorize.norm": "flagmega.dialects.ftt.rules.vectorize.norm",
    "flagmega.rules.ftt.vectorize.norm_apply": "flagmega.dialects.ftt.rules.vectorize.norm_apply",
    "flagmega.rules.ftt.vectorize.norm_stats": "flagmega.dialects.ftt.rules.vectorize.norm_stats",
    "flagmega.rules.ftt.vectorize.policy": "flagmega.dialects.ftt.rules.vectorize.policy",
    "flagmega.rules.ftt.vectorize.propagation": "flagmega.dialects.ftt.rules.vectorize.propagation",
    "flagmega.rules.ftt.vectorize.propagation.binary": "flagmega.dialects.ftt.rules.vectorize.propagation.binary",
    "flagmega.rules.ftt.vectorize.propagation.block_scaled_matmul": "flagmega.dialects.ftt.rules.vectorize.propagation.block_scaled_matmul",
    "flagmega.rules.ftt.vectorize.propagation.broadcast": "flagmega.dialects.ftt.rules.vectorize.propagation.broadcast",
    "flagmega.rules.ftt.vectorize.propagation.cast": "flagmega.dialects.ftt.rules.vectorize.propagation.cast",
    "flagmega.rules.ftt.vectorize.propagation.concat": "flagmega.dialects.ftt.rules.vectorize.propagation.concat",
    "flagmega.rules.ftt.vectorize.propagation.embedding": "flagmega.dialects.ftt.rules.vectorize.propagation.embedding",
    "flagmega.rules.ftt.vectorize.propagation.fold": "flagmega.dialects.ftt.rules.vectorize.propagation.fold",
    "flagmega.rules.ftt.vectorize.propagation.interleaved_projection": "flagmega.dialects.ftt.rules.vectorize.propagation.interleaved_projection",
    "flagmega.rules.ftt.vectorize.propagation.kda": "flagmega.dialects.ftt.rules.vectorize.propagation.kda",
    "flagmega.rules.ftt.vectorize.propagation.kda_input_projection": "flagmega.dialects.ftt.rules.vectorize.propagation.kda_input_projection",
    "flagmega.rules.ftt.vectorize.propagation.layout": "flagmega.dialects.ftt.rules.vectorize.propagation.layout",
    "flagmega.rules.ftt.vectorize.propagation.mhc_pre": "flagmega.dialects.ftt.rules.vectorize.propagation.mhc_pre",
    "flagmega.rules.ftt.vectorize.propagation.producer_demand": "flagmega.dialects.ftt.rules.vectorize.propagation.producer_demand",
    "flagmega.rules.ftt.vectorize.propagation.reduce_sum": "flagmega.dialects.ftt.rules.vectorize.propagation.reduce_sum",
    "flagmega.rules.ftt.vectorize.propagation.reshape": "flagmega.dialects.ftt.rules.vectorize.propagation.reshape",
    "flagmega.rules.ftt.vectorize.propagation.rope": "flagmega.dialects.ftt.rules.vectorize.propagation.rope",
    "flagmega.rules.ftt.vectorize.propagation.rotary_embedding": "flagmega.dialects.ftt.rules.vectorize.propagation.rotary_embedding",
    "flagmega.rules.ftt.vectorize.propagation.slice": "flagmega.dialects.ftt.rules.vectorize.propagation.slice",
    "flagmega.rules.ftt.vectorize.propagation.sparse_experts": "flagmega.dialects.ftt.rules.vectorize.propagation.sparse_experts",
    "flagmega.rules.ftt.vectorize.propagation.unary": "flagmega.dialects.ftt.rules.vectorize.propagation.unary",
    "flagmega.rules.ftt.vectorize.qkv_rope_with_cache": "flagmega.dialects.ftt.rules.vectorize.qkv_rope_with_cache",
    "flagmega.rules.ftt.vectorize.unary": "flagmega.dialects.ftt.rules.vectorize.unary",
    "flagmega.rules.ftt.vectorize.utility": "flagmega.dialects.ftt.rules.vectorize.utility",
    "flagmega.codegen.triton.abi.call_abi": "flagmega.abi.call_abi",
    "flagmega.codegen.triton.abi.distributed_abi": "flagmega.abi.distributed_abi",
    "flagmega.codegen.triton.abi.distribution": "flagmega.abi.distribution",
    "flagmega.codegen.triton.abi.function_pool_abi": "flagmega.abi.function_pool_abi",
    "flagmega.codegen.triton.abi.pool_abi": "flagmega.abi.pool_abi",
    "flagmega.codegen.triton.abi.runtime_binding": "flagmega.abi.runtime_binding",
    "flagmega.codegen.triton.abi.vectorization": "flagmega.abi.vectorization",
    "flagmega.codegen.triton.abi.pipeline_function_abi": "flagmega.abi.pipeline_function_abi",
    "flagmega.codegen.triton.descriptors.descriptor_resources": "flagmega.abi.descriptor_resources",
    "flagmega.codegen.triton.abi.corex_sme_abi": "flagmega.codegen.triton.layout.corex_sme_abi",
    "flagmega.codegen.triton.layout.dimension_expression": "flagmega.abi.dim_format",
    "flagmega.codegen.triton.layout.readonly_scalars": "flagmega.abi.readonly_scalars",
    "flagmega.codegen.triton.package_plan": "flagmega.abi.package_plan",
    "flagmega.codegen.triton.programs.execution_programs": "flagmega.targets.execution_programs",
    "flagmega.codegen.triton.programs.kernel_dispatch": "flagmega.abi.kernel_dispatch",
    "flagmega.codegen.triton.programs.function_schedule": "flagmega.abi.schedule",
    "flagmega.codegen.triton.programs.counter_lifetime": "flagmega.abi.counter_lifetime",
    "flagmega.codegen.triton.programs.program_dependencies": "flagmega.abi.program_dependencies",
    "flagmega.codegen.triton.renderers.recurrent.gdn_head_gates": "flagmega.codegen.gdn_head_gates",
    "flagmega.codegen.safe_expr": "flagmega.abi.safe_expr",
    "flagmega.codegen.triton.programs.diagnostics": "flagmega.codegen.package_diagnostics",
    "flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_direct":
        "flagmega.runtime.triton_kernels.whole_head_sm90_direct",
    "flagmega.codegen.triton.kernels.recurrent.gdn_recurrent.whole_head_sm90_phased":
        "flagmega.runtime.triton_kernels.whole_head_sm90_phased",
    "flagmega.codegen.triton.layout.ascend_extensions": "flagmega.runtime.triton_kernels.ascend_extensions",
    "flagmega.codegen.triton.renderers.attention.gqa_decode_attn_sm120":
        "flagmega.runtime.triton_kernels.gqa_decode_attn_sm120",
    "flagmega.codegen.triton.renderers.elementwise.rounded_arithmetic":
        "flagmega.runtime.triton_kernels.rounded_arithmetic",
    "flagmega.codegen.triton.renderers.moe.ascend_q4_0_routed": "flagmega.runtime.triton_kernels.ascend_q4_0_routed",
    "flagmega.codegen.triton.renderers.moe.fp32_router_logits_nvidia":
        "flagmega.runtime.triton_kernels.fp32_router_logits_nvidia",
    "flagmega.codegen.triton.renderers.moe.routed_bank_down": "flagmega.runtime.triton_kernels.routed_bank_down",
    "flagmega.codegen.triton.renderers.moe.routed_bank_gate_up": "flagmega.runtime.triton_kernels.routed_bank_gate_up",
    "flagmega.codegen.triton.renderers.moe.routed_kernels": "flagmega.runtime.triton_kernels.routed_kernels",
    "flagmega.codegen.triton.renderers.norm.norm_q8_sm120": "flagmega.runtime.triton_kernels.norm_q8_sm120",
    "flagmega.codegen.triton.renderers.quantized.ascend_shared_expert_planar":
        "flagmega.runtime.triton_kernels.ascend_shared_expert_planar",
    "flagmega.codegen.triton.renderers.quantized.ascend_small_block_proj":
        "flagmega.runtime.triton_kernels.ascend_small_block_proj",
    "flagmega.codegen.triton.renderers.quantized.ascend_vocab_gemv":
        "flagmega.runtime.triton_kernels.ascend_vocab_gemv",
    "flagmega.codegen.triton.renderers.quantized.dp4a": "flagmega.runtime.triton_kernels.dp4a",
    "flagmega.codegen.triton.renderers.quantized.ggml_quantization":
        "flagmega.runtime.triton_kernels.ggml_quantization",
    "flagmega.codegen.triton.renderers.quantized.ggml_quantization_gpu":
        "flagmega.runtime.triton_kernels.ggml_quantization_gpu",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_batch_reduce":
        "flagmega.runtime.triton_kernels.iq4_q8_batch_reduce",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_consumer_barrier":
        "flagmega.runtime.triton_kernels.iq4_q8_consumer_barrier",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_glu_wpr": "flagmega.runtime.triton_kernels.iq4_q8_glu_wpr",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_kernels": "flagmega.runtime.triton_kernels.iq4_q8_kernels",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_lm_head": "flagmega.runtime.triton_kernels.iq4_q8_lm_head",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_mlp_down_kernels":
        "flagmega.runtime.triton_kernels.iq4_q8_mlp_down_kernels",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_persistent_reduce":
        "flagmega.runtime.triton_kernels.iq4_q8_persistent_reduce",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_warp_row": "flagmega.runtime.triton_kernels.iq4_q8_warp_row",
    "flagmega.codegen.triton.renderers.quantized.iq4_xs_dp4a": "flagmega.runtime.triton_kernels.iq4_xs_dp4a",
    "flagmega.codegen.triton.renderers.quantized.swiglu_block_scaled_matmul":
        "flagmega.runtime.triton_kernels.swiglu_block_scaled_matmul",
    "flagmega.codegen.triton.renderers.recurrent.gdn_sm120_kernels":
        "flagmega.runtime.triton_kernels.gdn_sm120_kernels",
    "flagmega.codegen.triton.renderers.residual.ascend_hc_prologue":
        "flagmega.runtime.triton_kernels.ascend_hc_prologue",
    "flagmega.codegen.triton.renderers.residual.gated_residual_inject":
        "flagmega.runtime.triton_kernels.gated_residual_inject",
    "flagmega.codegen.triton.renderers.tensor.q8_packets": "flagmega.runtime.triton_kernels.q8_packets",
    "flagmega.runtime.nvidia_function_config": "flagmega.runtime.hal.nvidia_function_config",
    "flagmega.runtime.nvidia_tensor_map": "flagmega.runtime.hal.nvidia_tensor_map",
    "flagmega.codegen.cpp.program_abi": "flagmega.abi.cpp_program_abi",
    "flagmega.passes.graph.recurrent.fuse_sm120_gdn_q8": "flagmega.targets.nvidia.passes.fuse_sm120_gdn_q8",
    "flagmega.passes.lower_sm120_nvfp4": "flagmega.targets.nvidia.passes.lower_sm120_nvfp4",
    "flagmega.passes.graph.attention.form_sm90_pdl_frontend": "flagmega.targets.nvidia.passes.form_sm90_pdl_frontend",
    "flagmega.passes.graph.matmul.form_sm90_pdl_backend": "flagmega.targets.nvidia.passes.form_sm90_pdl_backend",
    "flagmega.passes.graph.attention.fuse_sm120_gqa_decode": "flagmega.targets.nvidia.passes.fuse_sm120_gqa_decode",
    "flagmega.passes.tir.fuse_sm120_norm_q8": "flagmega.targets.nvidia.passes.fuse_sm120_norm_q8",
    "flagmega.passes.tir.split_k_dense_glu": "flagmega.targets.nvidia.passes.split_k_dense_glu",
    "flagmega.ir.tir.kernel_materialization": "flagmega.abi.kernel_materialization",
    "flagmega.ir.norm_q8_contract": "flagmega.dialects.quantized_hw.ops._legacy_norm_q8_contract",
    "flagmega.ir.iq4_q8_contract": "flagmega.abi.iq4_q8_contract",
    "flagmega.abi.gdn_programs": "flagmega.dialects.quantized_hw.ops.gdn_programs",
    "flagmega.abi.dense_projection": "flagmega.dialects.nvidia_sm90.ops.dense_projection",
    "flagmega.abi.nvidia_shared_layout": "flagmega.dialects.nvidia_sm90.ops.shared_layout",
    "flagmega.abi.nvfp4_layout": "flagmega.dialects.quantized_hw.ops.nvfp4_layout",
})

# Intermediate paths published before the kernels moved to the runtime.
_INTERMEDIATE_RUNTIME_ALIASES = {
    "flagmega.abi.triton_kernels.ascend_extensions": "flagmega.runtime.triton_kernels.ascend_extensions",
    "flagmega.abi.triton_kernels.ascend_hc_prologue": "flagmega.runtime.triton_kernels.ascend_hc_prologue",
    "flagmega.abi.triton_kernels.ascend_q4_0_routed": "flagmega.runtime.triton_kernels.ascend_q4_0_routed",
    "flagmega.abi.triton_kernels.ascend_shared_expert_planar":
        "flagmega.runtime.triton_kernels.ascend_shared_expert_planar",
    "flagmega.abi.triton_kernels.ascend_small_block_proj": "flagmega.runtime.triton_kernels.ascend_small_block_proj",
    "flagmega.abi.triton_kernels.ascend_vocab_gemv": "flagmega.runtime.triton_kernels.ascend_vocab_gemv",
    "flagmega.abi.triton_kernels.dp4a": "flagmega.runtime.triton_kernels.dp4a",
    "flagmega.abi.triton_kernels.fp32_router_logits_nvidia":
        "flagmega.runtime.triton_kernels.fp32_router_logits_nvidia",
    "flagmega.abi.triton_kernels.gated_residual_inject": "flagmega.runtime.triton_kernels.gated_residual_inject",
    "flagmega.abi.triton_kernels.gdn_sm120_kernels": "flagmega.runtime.triton_kernels.gdn_sm120_kernels",
    "flagmega.abi.triton_kernels.ggml_quantization": "flagmega.runtime.triton_kernels.ggml_quantization",
    "flagmega.abi.triton_kernels.ggml_quantization_gpu": "flagmega.runtime.triton_kernels.ggml_quantization_gpu",
    "flagmega.abi.triton_kernels.gqa_decode_attn_sm120": "flagmega.runtime.triton_kernels.gqa_decode_attn_sm120",
    "flagmega.abi.triton_kernels.iq4_q8_batch_reduce": "flagmega.runtime.triton_kernels.iq4_q8_batch_reduce",
    "flagmega.abi.triton_kernels.iq4_q8_consumer_barrier": "flagmega.runtime.triton_kernels.iq4_q8_consumer_barrier",
    "flagmega.abi.triton_kernels.iq4_q8_glu_wpr": "flagmega.runtime.triton_kernels.iq4_q8_glu_wpr",
    "flagmega.abi.triton_kernels.iq4_q8_kernels": "flagmega.runtime.triton_kernels.iq4_q8_kernels",
    "flagmega.abi.triton_kernels.iq4_q8_lm_head": "flagmega.runtime.triton_kernels.iq4_q8_lm_head",
    "flagmega.abi.triton_kernels.iq4_q8_mlp_down_kernels": "flagmega.runtime.triton_kernels.iq4_q8_mlp_down_kernels",
    "flagmega.abi.triton_kernels.iq4_q8_persistent_reduce": "flagmega.runtime.triton_kernels.iq4_q8_persistent_reduce",
    "flagmega.abi.triton_kernels.iq4_q8_warp_row": "flagmega.runtime.triton_kernels.iq4_q8_warp_row",
    "flagmega.abi.triton_kernels.iq4_xs_dp4a": "flagmega.runtime.triton_kernels.iq4_xs_dp4a",
    "flagmega.abi.triton_kernels.norm_q8_sm120": "flagmega.runtime.triton_kernels.norm_q8_sm120",
    "flagmega.abi.triton_kernels.q8_packets": "flagmega.runtime.triton_kernels.q8_packets",
    "flagmega.abi.triton_kernels.rounded_arithmetic": "flagmega.runtime.triton_kernels.rounded_arithmetic",
    "flagmega.abi.triton_kernels.routed_bank_down": "flagmega.runtime.triton_kernels.routed_bank_down",
    "flagmega.abi.triton_kernels.routed_bank_gate_up": "flagmega.runtime.triton_kernels.routed_bank_gate_up",
    "flagmega.abi.triton_kernels.routed_kernels": "flagmega.runtime.triton_kernels.routed_kernels",
    "flagmega.abi.triton_kernels.swiglu_block_scaled_matmul":
        "flagmega.runtime.triton_kernels.swiglu_block_scaled_matmul",
    "flagmega.abi.triton_kernels.whole_head_sm90_direct": "flagmega.runtime.triton_kernels.whole_head_sm90_direct",
    "flagmega.abi.triton_kernels.whole_head_sm90_phased": "flagmega.runtime.triton_kernels.whole_head_sm90_phased",
}

_TRANSITIVE_MODULE_ALIASES = {
    "flagmega.abi.gdn_head_gates": "flagmega.codegen.gdn_head_gates",
    "flagmega.codegen.triton.kernels.gdn_recurrent.whole_head_sm90_direct":
        "flagmega.runtime.triton_kernels.whole_head_sm90_direct",
    "flagmega.codegen.triton.kernels.gdn_recurrent.whole_head_sm90_phased":
        "flagmega.runtime.triton_kernels.whole_head_sm90_phased",
    "flagmega.codegen.triton.gqa_decode_attn_sm120": "flagmega.runtime.triton_kernels.gqa_decode_attn_sm120",
    "flagmega.codegen.triton.ascend_q4_0_routed": "flagmega.runtime.triton_kernels.ascend_q4_0_routed",
    "flagmega.codegen.triton.routed_bank_down": "flagmega.runtime.triton_kernels.routed_bank_down",
    "flagmega.codegen.triton.routed_bank_gate_up": "flagmega.runtime.triton_kernels.routed_bank_gate_up",
    "flagmega.codegen.triton.sparse_experts.routed_kernels": "flagmega.runtime.triton_kernels.routed_kernels",
    "flagmega.codegen.triton.norm_q8_sm120": "flagmega.runtime.triton_kernels.norm_q8_sm120",
    "flagmega.codegen.triton.ascend_shared_expert_planar":
        "flagmega.runtime.triton_kernels.ascend_shared_expert_planar",
    "flagmega.codegen.triton.ascend_small_block_proj": "flagmega.runtime.triton_kernels.ascend_small_block_proj",
    "flagmega.codegen.triton.ascend_vocab_gemv": "flagmega.runtime.triton_kernels.ascend_vocab_gemv",
    "flagmega.codegen.triton.ggml_quantization": "flagmega.runtime.triton_kernels.ggml_quantization",
    "flagmega.codegen.triton.iq4_q8_batch_reduce": "flagmega.runtime.triton_kernels.iq4_q8_batch_reduce",
    "flagmega.codegen.triton.iq4_q8_consumer_barrier": "flagmega.runtime.triton_kernels.iq4_q8_consumer_barrier",
    "flagmega.codegen.triton.iq4_q8_glu_wpr": "flagmega.runtime.triton_kernels.iq4_q8_glu_wpr",
    "flagmega.codegen.triton.iq4_q8_kernels": "flagmega.runtime.triton_kernels.iq4_q8_kernels",
    "flagmega.codegen.triton.iq4_q8_lm_head": "flagmega.runtime.triton_kernels.iq4_q8_lm_head",
    "flagmega.codegen.triton.iq4_q8_mlp_down_kernels": "flagmega.runtime.triton_kernels.iq4_q8_mlp_down_kernels",
    "flagmega.codegen.triton.iq4_q8_persistent_reduce": "flagmega.runtime.triton_kernels.iq4_q8_persistent_reduce",
    "flagmega.codegen.triton.iq4_q8_warp_row": "flagmega.runtime.triton_kernels.iq4_q8_warp_row",
    "flagmega.codegen.triton.iq4_xs_dp4a": "flagmega.runtime.triton_kernels.iq4_xs_dp4a",
    "flagmega.codegen.triton.swiglu_block_scaled_matmul": "flagmega.runtime.triton_kernels.swiglu_block_scaled_matmul",
    "flagmega.codegen.triton.gdn_sm120_kernels": "flagmega.runtime.triton_kernels.gdn_sm120_kernels",
    "flagmega.codegen.triton.ascend_hc_prologue": "flagmega.runtime.triton_kernels.ascend_hc_prologue",
    "flagmega.codegen.triton.gated_residual_inject": "flagmega.runtime.triton_kernels.gated_residual_inject",

    "flagmega.targets.nvidia.block_fp8": "flagmega.codegen.triton.catalogs.quantized.block_fp8",
    "flagmega.targets.nvidia.delta_rule": "flagmega.codegen.triton.catalogs.recurrent.delta_rule",
    "flagmega.targets.nvidia.dense_lhs_staging": "flagmega.codegen.triton.catalogs.matmul.dense_lhs_staging",
    "flagmega.targets.nvidia.dense_matmul": "flagmega.codegen.triton.catalogs.matmul.dense_matmul",
    "flagmega.targets.nvidia.dsa_paged_attention": "flagmega.codegen.triton.catalogs.attention.dsa_paged_attention",
    "flagmega.targets.nvidia.gdn": "flagmega.codegen.triton.catalogs.recurrent.gdn",
    "flagmega.targets.nvidia.kda_input_projection": "flagmega.codegen.triton.catalogs.recurrent.kda_input_projection",
    "flagmega.targets.nvidia.matmul_glu": "flagmega.codegen.triton.catalogs.quantized.matmul_glu",
    "flagmega.targets.nvidia.mhc": "flagmega.codegen.triton.catalogs.residual.mhc",
    "flagmega.targets.nvidia.mla": "flagmega.codegen.triton.catalogs.attention.mla",
    "flagmega.targets.nvidia.packed_qkv": "flagmega.codegen.triton.catalogs.matmul.packed_qkv",
    "flagmega.targets.nvidia.partitioned_block_scaled_linear": "flagmega.codegen.triton.catalogs.quantized.partitioned_block_scaled_linear",
    "flagmega.targets.nvidia.partitioned_linear": "flagmega.codegen.triton.catalogs.matmul.partitioned_linear",
    "flagmega.targets.nvidia.routed_bank_down": "flagmega.codegen.triton.catalogs.moe.routed_bank_down",
    "flagmega.targets.nvidia.shared_expert_and_inject": "flagmega.codegen.triton.catalogs.quantized.swiglu_block_scaled_matmul",
    "flagmega.targets.nvidia.sparse_experts": "flagmega.codegen.triton.catalogs.moe.sparse_experts",
    "flagmega.targets.nvidia.sparse_experts_ordered": "flagmega.codegen.triton.catalogs.moe.sparse_experts_ordered",
    "flagmega.targets.nvidia.split_k_dense_glu": "flagmega.codegen.triton.catalogs.matmul.split_k_dense_glu",
    "flagmega.targets.nvidia.split_n_gemv": "flagmega.codegen.triton.catalogs.matmul.split_n_gemv",
    "flagmega.codegen.triton.renderers.quantized.iq4_q8_sm120": "flagmega.codegen.triton.candidates.quantized.iq4_q8_sm120",
    "flagmega.codegen.triton.renderers.norm.norm_q8_sm120_metadata": "flagmega.codegen.triton.candidates.norm.norm_q8_sm120",
    "flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata": "flagmega.codegen.triton.candidates.recurrent.gdn_fused_q8",
    "flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata": "flagmega.codegen.triton.candidates.attention.gqa_decode_attn",
    "flagmega.codegen.triton.execution_programs": "flagmega.targets.execution_programs",
    "flagmega.codegen.triton.descriptor_resources": "flagmega.abi.descriptor_resources",
    "flagmega.codegen.triton.diagnostics": "flagmega.codegen.package_diagnostics",
    "flagmega.passes.fuse_sm120_gqa_decode": "flagmega.targets.nvidia.passes.fuse_sm120_gqa_decode",
    "flagmega.passes.fuse_sm120_gdn_q8": "flagmega.targets.nvidia.passes.fuse_sm120_gdn_q8",
    "flagmega.codegen.triton.call_abi": "flagmega.abi.call_abi",
    "flagmega.codegen.triton.distributed_abi": "flagmega.abi.distributed_abi",
    "flagmega.codegen.triton.distribution": "flagmega.abi.distribution",
    "flagmega.codegen.triton.function_pool_abi": "flagmega.abi.function_pool_abi",
    "flagmega.codegen.triton.pool_abi": "flagmega.abi.pool_abi",
    "flagmega.codegen.triton.runtime_binding": "flagmega.abi.runtime_binding",
    "flagmega.codegen.triton.vectorization": "flagmega.abi.vectorization",
    "flagmega.codegen.triton.pipeline_function_abi": "flagmega.abi.pipeline_function_abi",
    "flagmega.codegen.triton.corex_sme_abi": "flagmega.codegen.triton.layout.corex_sme_abi",
    "flagmega.codegen.triton.dimension_expression": "flagmega.abi.dim_format",
    "flagmega.codegen.triton.readonly_scalars": "flagmega.abi.readonly_scalars",
    "flagmega.codegen.triton.kernel_dispatch": "flagmega.abi.kernel_dispatch",
    "flagmega.codegen.triton.function_schedule": "flagmega.abi.schedule",
    "flagmega.codegen.triton.counter_lifetime": "flagmega.abi.counter_lifetime",
    "flagmega.codegen.triton.program_dependencies": "flagmega.abi.program_dependencies",
    "flagmega.ir.ops.nn.attention._dsa_indexer_state": "flagmega.ir.state_schemas.dsa_indexer",
    "flagmega.ir.ops.nn.attention._paged_attention_state": "flagmega.ir.state_schemas.paged_attention",
    "flagmega.ir.ops.nn.attention.packed_qwen3_paged_attention": "flagmega.dialects.models.ops.packed_qwen3_paged_attention",
    "flagmega.ir.ops.nn.attention.qwen3_paged_attention": "flagmega.dialects.models.ops.qwen3_paged_attention",
    "flagmega.ir.ops.nn.norm.add_rms_norm_q8_prepare": "flagmega.dialects.quantized_hw.ops.add_rms_norm_q8_prepare",
    "flagmega.ir.ops.nn.norm.dual_rms_norm_q8_prepare": "flagmega.dialects.quantized_hw.ops.dual_rms_norm_q8_prepare",
    "flagmega.ir.ops.nn.norm.norm_apply_q8_prepare": "flagmega.dialects.quantized_hw.ops.norm_apply_q8_prepare",
    "flagmega.ir.ops.nn.quantized.iq4_xs_q8_1_glu": "flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_glu",
    "flagmega.ir.ops.nn.quantized.iq4_xs_q8_1_interleaved_projection": "flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_interleaved_projection",
    "flagmega.ir.ops.nn.recurrent._gdn_state": "flagmega.ir.state_schemas.gdn",
    "flagmega.ir.ops.nn.recurrent._kda_state": "flagmega.ir.state_schemas.kda",
    "flagmega.ir.ops.nn.recurrent.gdn_fused_q8": "flagmega.dialects.quantized_hw.ops.gdn_fused_q8",
    "flagmega.ir.ops.nn.residual.qwen4_hc_pre": "flagmega.dialects.models.ops.qwen4_hc_pre",
}

_SPLIT_EXPORTS = {
    "flagmega.ir.decode_contract": {
        "supports_sm120_ordinary_decode": "flagmega.targets.nvidia.sm120_decode_policy",
    },
    "flagmega.ir.ops.nn._dsa_indexer_state": {
        "DsaIndexerState": "flagmega.runtime.states.dsa_indexer",
        "create_dsa_indexer_state": "flagmega.runtime.states.dsa_indexer",
    },
    "flagmega.ir.ops.nn._gdn_state": {
        "GatedDeltaNetState": "flagmega.runtime.states.gdn",
        "_torch": "flagmega.abi.states.gdn",
        "create_gdn_state": "flagmega.runtime.states.gdn",
    },
    "flagmega.ir.ops.nn._kda_state": {
        "KdaState": "flagmega.runtime.states.kda",
        "_raise_dtype": "flagmega.abi.states.kda",
        "_torch": "flagmega.abi.states.kda",
        "_torch_dtype": "flagmega.abi.states.kda",
        "create_kda_state": "flagmega.runtime.states.kda",
    },
    "flagmega.ir.ops.nn._paged_attention_state": {
        "PagedAttentionState": "flagmega.runtime.states.paged_attention",
        "_scalar_bool": "flagmega.runtime.states.paged_attention",
        "_scalar_int": "flagmega.runtime.states.paged_attention",
        "_torch": "flagmega.abi.states.paged_attention",
        "create_paged_attention_state": "flagmega.runtime.states.paged_attention",
    },
    "flagmega.ir.ops.nn.attention._dsa_indexer_state": {
        "DsaIndexerState": "flagmega.runtime.states.dsa_indexer",
        "create_dsa_indexer_state": "flagmega.runtime.states.dsa_indexer",
    },
    "flagmega.ir.ops.nn.attention._paged_attention_state": {
        "PagedAttentionState": "flagmega.runtime.states.paged_attention",
        "_scalar_bool": "flagmega.runtime.states.paged_attention",
        "_scalar_int": "flagmega.runtime.states.paged_attention",
        "_torch": "flagmega.abi.states.paged_attention",
        "create_paged_attention_state": "flagmega.runtime.states.paged_attention",
    },
    "flagmega.ir.ops.nn.recurrent._gdn_state": {
        "GatedDeltaNetState": "flagmega.runtime.states.gdn",
        "_torch": "flagmega.abi.states.gdn",
        "create_gdn_state": "flagmega.runtime.states.gdn",
    },
    "flagmega.ir.ops.nn.recurrent._kda_state": {
        "KdaState": "flagmega.runtime.states.kda",
        "_raise_dtype": "flagmega.abi.states.kda",
        "_torch": "flagmega.abi.states.kda",
        "_torch_dtype": "flagmega.abi.states.kda",
        "create_kda_state": "flagmega.runtime.states.kda",
    },

    "flagmega.codegen.triton.iq4_q8_renderer": dict.fromkeys(
        ("register", "q8_program_options", "_dispatch", "_dispatch_validate"),
        "flagmega.codegen.triton.renderers.quantized.iq4_q8_dispatch",
    ),
    "flagmega.codegen.triton.iq4_streaming_renderer": {
        "interleaved": "flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer",
    },
    "flagmega.codegen.triton.renderers.misc": {
        "Mapping": "collections.abc",
        **dict.fromkeys(
            ("_local_domain", "_next_power_of_two"),
            "flagmega.codegen.triton.renderers.common",
        ),
        **dict.fromkeys(
            ("_canonical_writer_active", "_chip_local_owner_group", "_mesh_coordinate"),
            "flagmega.codegen.triton.renderers.distributed.boxing",
        ),
        "_greedy_sample_call": "flagmega.codegen.triton.renderers.sampling.greedy_sample",
        **dict.fromkeys(
            ("_ple_short_conv_call", "_ple_group_call", "_ple_grouped_gate_call",
             "_ple_gated_norm_call", "_ple_gate_call"),
            "flagmega.codegen.triton.renderers.recurrent.ple",
        ),
    },
    "flagmega.codegen.triton.candidates.simple": {
        **dict.fromkeys(("Candidate", "TensorType"), "flagmega.ir"),
        **dict.fromkeys(
            ("ELEMENTWISE_OP_NAMES", "configured_vector_schedule", "vectorization_contract"),
            "flagmega.abi.vectorization",
        ),
        "is_fully_sharded_across_placement": "flagmega.ir.distributed_type",
        **dict.fromkeys(("_proposal", "_default_proposal"), "flagmega.codegen.triton.candidates.core"),
        **dict.fromkeys(
            ("ElementwiseCandidateProvider", "_elementwise_semantic_op", "_elementwise_vector_schedule"),
            "flagmega.codegen.triton.candidates.elementwise.elementwise",
        ),
        **dict.fromkeys(
            ("HcPreCandidateProvider", "HyperInjectCandidateProvider"),
            "flagmega.codegen.triton.candidates.residual.hyper_connections",
        ),
        "EmbeddingCandidateProvider": "flagmega.codegen.triton.candidates.embedding.embedding",
        "GreedySampleCandidateProvider": "flagmega.codegen.triton.candidates.sampling.greedy_sample",
        **dict.fromkeys(
            ("RmsNormCandidateProvider", "_rms_vector_schedule"),
            "flagmega.codegen.triton.candidates.norm.rms_norm",
        ),
        **dict.fromkeys(
            ("GdnCandidateProvider", "_configure_gdn", "_gdn_applicable"),
            "flagmega.codegen.triton.candidates.recurrent.gdn",
        ),
    },
    "flagmega.codegen.triton.candidates.routing": {
        "ClassVar": "typing",
        "_NamedFamilyCandidateProvider": "flagmega.codegen.triton.candidates.core",
        "KdaCandidateProvider": "flagmega.codegen.triton.candidates.recurrent.kda",
        "MhcCandidateProvider": "flagmega.codegen.triton.candidates.residual.mhc",
    },
    "flagmega.codegen.triton.candidates.shared_expert_and_inject": {
        "GatedResidualInjectCandidateProvider": "flagmega.codegen.triton.candidates.residual.gated_residual_inject",
    },
    "flagmega.targets.nvidia.shared_expert_and_inject": {
        "INJECT_IMPLEMENTATIONS": "flagmega.codegen.triton.catalogs.residual.gated_residual_inject",
    },
}
# Public package-level exports from before the dialect split. Resolve them
# only when an external caller requests a legacy attribute.
_LEGACY_PACKAGE_EXPORTS = {
    "flagmega.ir.ops.math": {
        "IQ4XSQ8_1MatMul": ("flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_matmul", "IQ4XSQ8_1MatMul"),
        "Q6KQ8_1Prepare": ("flagmega.dialects.quantized_hw.ops.q6_k_q8_1_prepare", "Q6KQ8_1Prepare"),
        "Q8_1Prepare": ("flagmega.dialects.quantized_hw.ops.q8_1_prepare", "Q8_1Prepare"),
    },
    "flagmega.ir.ops.nn": {
        "AddRMSNormQ8Prepare": ("flagmega.dialects.quantized_hw.ops.add_rms_norm_q8_prepare", "AddRMSNormQ8Prepare"),
        "DsaIndexerState": ("flagmega.abi.states.dsa_indexer", "DsaIndexerState"),
        "DualRMSNormQ8Prepare": ("flagmega.dialects.quantized_hw.ops.dual_rms_norm_q8_prepare", "DualRMSNormQ8Prepare"),
        "GdnFusedQ8": ("flagmega.dialects.quantized_hw.ops.gdn_fused_q8", "GdnFusedQ8"),
        "IQ4XSQ8_1Glu": ("flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_glu", "IQ4XSQ8_1Glu"),
        "IQ4XSQ8_1InterleavedProjection": ("flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_interleaved_projection", "IQ4XSQ8_1InterleavedProjection"),
        "MatMulResidual": ("flagmega.dialects.nvidia_sm90.ops.sm90_pdl_backend", "MatMulResidual"),
        "NormApplyQ8Prepare": ("flagmega.dialects.quantized_hw.ops.norm_apply_q8_prepare", "NormApplyQ8Prepare"),
        "PackedQwen3PagedAttention": ("flagmega.dialects.models.ops.packed_qwen3_paged_attention", "PackedQwen3PagedAttention"),
        "Qwen3PagedAttention": ("flagmega.dialects.models.ops.qwen3_paged_attention", "Qwen3PagedAttention"),
        "Qwen4HcPre": ("flagmega.dialects.models.ops.qwen4_hc_pre", "Qwen4HcPre"),
        "RmsDenseMatMulGlu": ("flagmega.dialects.nvidia_sm90.ops.sm90_pdl_backend", "RmsDenseMatMulGlu"),
        "RmsLmHeadArgmax": ("flagmega.dialects.nvidia_sm90.ops.sm90_pdl_backend", "RmsLmHeadArgmax"),
        "RmsQkvProj": ("flagmega.dialects.nvidia_sm90.ops.sm90_pdl_frontend", "RmsQkvProj"),
        "RopeKvCacheGqaDecode": ("flagmega.dialects.nvidia_sm90.ops.sm90_pdl_frontend", "RopeKvCacheGqaDecode"),
        "_dsa_indexer_state": ("flagmega.ir.ops.nn.attention._dsa_indexer_state", None),
        "_gdn_state": ("flagmega.ir.ops.nn.recurrent._gdn_state", None),
        "_kda_state": ("flagmega.ir.ops.nn.recurrent._kda_state", None),
        "_paged_attention_state": ("flagmega.ir.ops.nn.attention._paged_attention_state", None),
        "add_rms_norm_q8_prepare": ("flagmega.dialects.quantized_hw.ops.add_rms_norm_q8_prepare", None),
        "dual_rms_norm_q8_prepare": ("flagmega.dialects.quantized_hw.ops.dual_rms_norm_q8_prepare", None),
        "gdn_fused_q8": ("flagmega.dialects.quantized_hw.ops.gdn_fused_q8", None),
        "iq4_xs_q8_1_glu": ("flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_glu", None),
        "iq4_xs_q8_1_interleaved_projection": ("flagmega.dialects.quantized_hw.ops.iq4_xs_q8_1_interleaved_projection", None),
        "norm_apply_q8_prepare": ("flagmega.dialects.quantized_hw.ops.norm_apply_q8_prepare", None),
        "nvfp4": ("flagmega.dialects.quantized_hw.ops.nvfp4", None),
        "packed_qwen3_paged_attention": ("flagmega.dialects.models.ops.packed_qwen3_paged_attention", None),
        "qwen3_paged_attention": ("flagmega.dialects.models.ops.qwen3_paged_attention", None),
        "qwen4_hc_pre": ("flagmega.dialects.models.ops.qwen4_hc_pre", None),
    },
    "flagmega.ir.ops.tensors": {
        "nvfp4_packing": ("flagmega.dialects.quantized_hw.ops.nvfp4_packing", None),
    },
}

_LEGACY_ALL = {
    "flagmega.codegen.triton.candidates.simple": (
        "BlockFp8CandidateProvider",
        "ElementwiseCandidateProvider",
        "EmbeddingCandidateProvider",
        "GdnCandidateProvider",
        "GreedySampleCandidateProvider",
        "MatmulGluCandidateProvider",
        "RmsNormCandidateProvider",
    ),
    "flagmega.codegen.triton.renderers.sparse_experts": (
        "routed_bank_down_call",
        "routed_bank_gate_up_call",
        "routing_call",
        "sparse_experts_down_call",
        "sparse_experts_gate_up_call",
        "sparse_experts_routes_call",
    ),
}
_SPEC_ATTRIBUTES = {"__name__", "__spec__", "__package__", "__loader__", "__path__"}
_LEGACY_PACKAGES = {name.rpartition(".")[0] for name in RELOCATED_MODULE_ALIASES}
_LEGACY_SPARSE_EXPERTS = "flagmega.codegen.triton.sparse_experts"


def rewrite_relocated_from_imports(
    source: bytes, replacements: Mapping[str, str], *, resolve_symbols: bool = True,
) -> tuple[bytes, dict[str, str]]:
    """Rewrite absolute from-import module names, preserving all other source bytes."""
    reviewed = {**RELOCATED_MODULE_ALIASES, **_TRANSITIVE_MODULE_ALIASES, **_INTERMEDIATE_RUNTIME_ALIASES}
    for original, replacement in replacements.items():
        if reviewed.get(original) != replacement and reviewed.get(replacement) != original:
            raise ValueError(f"unreviewed kernel import relocation: {original} -> {replacement}")

    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    used = {}
    # Rewrite in reverse source order to keep earlier AST offsets valid.
    imports = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
         and node.level == 0 and node.module in replacements),
        key=lambda node: (node.lineno, node.col_offset),
        reverse=True,
    )
    for node in imports:
        original = node.module
        replacement = replacements[original]
        relocation = f"{original} -> {replacement}"
        if any(alias.name == "*" for alias in node.names):
            raise ValueError(f"kernel import relocation disallows wildcard imports from {original}")
        if resolve_symbols:
            try:
                original_module = import_module(original)
                replacement_module = import_module(replacement)
            except ImportError as error:
                raise ValueError(f"cannot load kernel import relocation {relocation}: {error}") from error
            for alias in node.names:
                name = alias.name
                try:
                    original_value = getattr(original_module, name)
                    replacement_value = getattr(replacement_module, name)
                except AttributeError as error:
                    raise ValueError(f"missing symbol {name!r} in kernel import relocation {relocation}: {error}") from error
                if original_value is not replacement_value:
                    raise ValueError(f"symbol {name!r} differs in kernel import relocation {relocation}")
        line = lines[node.lineno - 1]
        start = node.col_offset
        prefix = f"from {original} import ".encode()
        if not line[start:].startswith(prefix):
            raise ValueError(f"kernel import relocation requires a literal from-import for {original}")
        module_start = start + len(b"from ")
        lines[node.lineno - 1] = line[:module_start] + replacement.encode() + line[module_start + len(original):]
        used[original] = replacement
    return b"".join(lines), used


def runtime_source_relocations() -> dict[str, str]:
    """Reviewed historical paths for standalone Triton device functions."""
    return {name: destination for name, destination in
            {**RELOCATED_MODULE_ALIASES, **_TRANSITIVE_MODULE_ALIASES, **_INTERMEDIATE_RUNTIME_ALIASES}.items()
            if destination.startswith("flagmega.runtime.triton_kernels.")}


def canonicalize_relocated_from_imports(source: bytes, *, resolve_symbols: bool = True) -> tuple[bytes, dict[str, str]]:
    """Normalize all reviewed import paths in previously emitted source."""
    return rewrite_relocated_from_imports(source, {
        **RELOCATED_MODULE_ALIASES, **_TRANSITIVE_MODULE_ALIASES, **_INTERMEDIATE_RUNTIME_ALIASES,
    }, resolve_symbols=resolve_symbols)


def intermediate_runtime_imports(source: bytes) -> bytes:
    """Restore the normalized Triton imports used by early launch ABI writers."""
    reverse = {destination: original for original, destination in _INTERMEDIATE_RUNTIME_ALIASES.items()}
    return rewrite_relocated_from_imports(source, reverse, resolve_symbols=False)[0]


def relocated_package_attribute(package_name: str, name: str):
    entry = _LEGACY_PACKAGE_EXPORTS.get(package_name, {}).get(name)
    if entry is None:
        raise AttributeError(f"module {package_name!r} has no attribute {name!r}")
    destination, symbol = entry
    module = import_module(destination)
    return module if symbol is None else getattr(module, symbol)


def _legacy_api(module_name, canonical):
    if module_name in ('flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata', "flagmega.codegen.triton.gdn_fused_q8_metadata"):
        def distributed_provider():
            from importlib import import_module

            providers = import_module("flagmega.targets.nvidia.distributed_providers")
            return providers.gdn_fused_q8_distributed_provider()

        return (distributed_provider,)

    if module_name in ('flagmega.codegen.triton.renderers.attention.gqa_decode_attn_metadata', "flagmega.codegen.triton.gqa_decode_attn_metadata"):
        def distributed_provider():
            from importlib import import_module

            providers = import_module("flagmega.targets.nvidia.distributed_providers")
            return providers.gqa_decode_distributed_provider()

        return (distributed_provider,)

    if module_name == "flagmega.codegen.triton.iq4_streaming_renderer":
        def register():
            interleaved = import_module("flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer").interleaved

            return canonical.register(interleaved)

        def encode_default(raw):
            interleaved_projection_call = import_module(
                "flagmega.codegen.triton.renderers.matmul.interleaved_projection_renderer"
            ).interleaved_projection_call

            return canonical.encode_default(raw, interleaved_call=interleaved_projection_call)

        return register, encode_default

    if module_name == "flagmega.passes.insert_iq4_q8_preparation":
        class InsertIQ4Q8Preparation(canonical.InsertIQ4Q8Preparation):
            def __init__(self, *, share_same_source=False, projection_shapes=None, qualified_only=False):
                self.qualified_only = qualified_only
                qualified_variant = None
                if qualified_only:
                    qualified_variant = import_module(
                        "flagmega.codegen.triton.candidates.quantized.iq4_q8_sm120"
                    ).variant
                super().__init__(share_same_source=share_same_source, projection_shapes=projection_shapes,
                                 qualified_variant=qualified_variant)

        def insert_iq4_q8_preparation(module, target=None):
            policy = getattr(target, "iq4_q8_preparation_policy", None)
            if policy is not None:
                return policy(module)
            projection_shapes = None
            if module.metadata.get("iq4_q8_share_same_source") is True:
                projection_shapes = import_module("flagmega.abi.iq4_q8_contract").supports_projection_shape
            return canonical.insert_iq4_q8_preparation(module, projection_shapes=projection_shapes)

        return InsertIQ4Q8Preparation, insert_iq4_q8_preparation

    return ()


class _RelocatedModuleLoader(Loader):
    def __init__(self, target_name, package_loader=None):
        self.target_name = target_name
        self.package_loader = package_loader

    def create_module(self, spec):
        # The import machinery initializes the alias's import metadata.
        return None

    def exec_module(self, module):
        if self.package_loader is not None:
            self.package_loader.exec_module(module)
        target = import_module(self.target_name)
        attributes = {name: value for name, value in vars(target).items() if name not in _SPEC_ATTRIBUTES}
        if self.package_loader is not None:
            for name, value in vars(module).items():
                if isinstance(value, ModuleType) and value.__name__ == f"{module.__name__}.{name}":
                    attributes.pop(name, None)
        module.__dict__.update(attributes)
        legacy_exports = _legacy_api(module.__name__, target)
        split_exports = _SPLIT_EXPORTS.get(module.__name__, {})
        for export in legacy_exports:
            export.__module__ = module.__name__
            export.__qualname__ = export.__name__
            module.__dict__[export.__name__] = export
        if module.__name__ in _LEGACY_ALL:
            module.__all__ = list(_LEGACY_ALL[module.__name__])
        elif "__all__" in attributes or self.package_loader is not None or split_exports:
            # Use the target's exports for package aliases and advertise lazy split exports.
            target_exports = (attributes["__all__"] if "__all__" in attributes
                              else (name for name in attributes if not name.startswith("_")))
            module.__all__ = list(dict.fromkeys((
                *target_exports,
                *(export.__name__ for export in legacy_exports if not export.__name__.startswith("_")),
                *(name for name in split_exports if not name.startswith("_")),
            )))

        def __getattr__(name):
            destination = split_exports.get(name)
            return getattr(import_module(destination) if destination else target, name)

        module.__getattr__ = __getattr__


def register_shadowed_module_aliases(package_name: str) -> None:
    """Allow explicit legacy imports while preserving the package's callable exports."""
    for old, new in _SHADOWED_MODULE_RELOCATIONS[package_name.removeprefix("flagmega.")].items():
        name = f"{package_name}.{old}"
        if name not in sys.modules:
            loader = _RelocatedModuleLoader(f"{package_name}.{new}")
            module = module_from_spec(ModuleSpec(name, loader))
            loader.exec_module(module)
            sys.modules[name] = module


class _RelocatedModuleFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        target_name = (
            RELOCATED_MODULE_ALIASES.get(fullname) or _TRANSITIVE_MODULE_ALIASES.get(fullname)
            or _INTERMEDIATE_RUNTIME_ALIASES.get(fullname)
        )
        if target_name is None:
            if fullname in {_LEGACY_SPARSE_EXPERTS, "flagmega.codegen.triton.abi", "flagmega.abi.triton_kernels"}:
                # The old package was empty. Its children have individual relocations.
                return ModuleSpec(fullname, loader=None, is_package=True)
            return None
        if target_name.startswith(fullname + "."):
            # The old module name is also a real package containing the relocated module.
            spec = PathFinder.find_spec(fullname, path)
            if spec is not None and spec.submodule_search_locations is not None:
                spec.loader = _RelocatedModuleLoader(target_name, spec.loader)
                return spec
        return ModuleSpec(
            fullname, _RelocatedModuleLoader(target_name), is_package=fullname in _LEGACY_PACKAGES,
        )


def install_relocation_finder() -> None:
    if not any(isinstance(finder, _RelocatedModuleFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _RelocatedModuleFinder())
