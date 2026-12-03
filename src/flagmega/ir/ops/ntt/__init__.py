# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent NTT representation operations."""

from flagmega.ir.ops.ntt.add_norm_stats import (
    AddNormStats,
    can_materialize_sum_partial,
)
from flagmega.ir.ops.ntt.gather_reduce_norm_apply import (
    GatherReduceNormApply,
)
from flagmega.ir.ops.ntt.gather_reduce_qkv_rope_with_cache import GatherReduceQKVRoPEWithCache
from flagmega.ir.ops.ntt.gather_reduce_add_norm_apply import (
    GatherReduceAddNormApply,
)
from flagmega.ir.ops.ntt.matmul_norm_stats import MatMulNormStats
from flagmega.ir.ops.ntt.packed_matmul import PackedMatMul
from flagmega.ir.ops.ntt.packed_qkv_parallel_linear import PackedQKVParallelLinear
from flagmega.ir.ops.ntt.packed_qkv_parallel_linear_combine import (
    PackedQKVParallelLinearCombine,
    can_materialize_packed_qkv,
)
from flagmega.ir.ops.ntt.paged_attention_combine import PagedAttentionCombine
from flagmega.ir.ops.ntt.paged_attention_gated_combine import PagedAttentionGatedCombine
from flagmega.ir.ops.ntt.paged_attention_partial import PagedAttentionPartial
from flagmega.ir.ops.ntt.vectorized_cast import VectorizedCast
from flagmega.ir.ops.ntt.vectorized_add_norm_stats import VectorizedAddNormStats
from flagmega.ir.ops.ntt.vectorized_rope import VectorizedRoPE
from flagmega.ir.ops.ntt.rms_packed_dense_matmul_glu import RmsPackedDenseMatMulGlu
from flagmega.ir.ops.ntt.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatMulGlu
from flagmega.ir.ops.ntt.sparse_experts import DispatchedExpertsGateUp, SparseExpertsDownCombine
from flagmega.ir.ops.ntt.split_k_dense_glu import SplitKDenseGluProjection, SplitKDenseGluEpilogue

__all__ = [
    "SplitKDenseGluProjection",
    "SplitKDenseGluEpilogue",
    "RmsPackedDenseMatMulGlu",
    "PartialRmsPackedDenseMatMulGlu",
    "DispatchedExpertsGateUp",
    "SparseExpertsDownCombine",
    "GatherReduceAddNormApply",
    "GatherReduceNormApply",
    "GatherReduceQKVRoPEWithCache",
    "AddNormStats",
    "MatMulNormStats",
    "PackedMatMul",
    "PackedQKVParallelLinear",
    "PackedQKVParallelLinearCombine",
    "PagedAttentionCombine",
    "PagedAttentionGatedCombine",
    "PagedAttentionPartial",
    "VectorizedCast",
    "VectorizedAddNormStats",
    "VectorizedRoPE",
    "can_materialize_sum_partial",
    "can_materialize_packed_qkv",
]
