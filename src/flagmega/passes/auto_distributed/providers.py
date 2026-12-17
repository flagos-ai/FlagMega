# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compatibility exports for the split implementation."""

from flagmega.passes.auto_distributed._providers_attention import (
    EmbeddingCandidateProvider as EmbeddingCandidateProvider,
    PackedQKVParallelLinearCandidateProvider as PackedQKVParallelLinearCandidateProvider,
    PackedQKVParallelLinearCombineCandidateProvider as PackedQKVParallelLinearCombineCandidateProvider,
    _PACKED_QKV_OBJECTIVE as _PACKED_QKV_OBJECTIVE,
    _have_coupled_qkv_output_policies as _have_coupled_qkv_output_policies,
    _packed_qkv_combine_cost as _packed_qkv_combine_cost,
    _packed_qkv_local_shape_cost as _packed_qkv_local_shape_cost,
    _packed_qkv_materialized_type as _packed_qkv_materialized_type,
    _qkv_tail_types as _qkv_tail_types,
    _same_tuple_tensors as _same_tuple_tensors,
    _target_qkv_cost as _target_qkv_cost,
)
from flagmega.passes.auto_distributed._providers_core import (
    _axis_divides as _axis_divides,
    _can_split as _can_split,
    _candidate_id as _candidate_id,
    _cost_candidate as _cost_candidate,
    _ir_type_bytes as _ir_type_bytes,
    _matmul_work as _matmul_work,
    _mesh_axis_combinations as _mesh_axis_combinations,
    _replicated as _replicated,
    _shard_count as _shard_count,
    _tensor_bytes as _tensor_bytes,
)
from flagmega.passes.auto_distributed._providers_elementwise import (
    BinaryCandidateProvider as BinaryCandidateProvider,
    BroadcastCandidateProvider as BroadcastCandidateProvider,
)
from flagmega.passes.auto_distributed._providers_matmul import (
    MatMulCandidateProvider as MatMulCandidateProvider,
    MatMulGluCandidateProvider as MatMulGluCandidateProvider,
    _is_scale_group_aligned_reduction as _is_scale_group_aligned_reduction,
)
from flagmega.passes.auto_distributed._providers_recurrent import (
    GdnConvolutionCandidateProvider as GdnConvolutionCandidateProvider,
    GdnRecurrentCandidateProvider as GdnRecurrentCandidateProvider,
    _gdn_direct_partial_candidates as _gdn_direct_partial_candidates,
    _gdn_ragged_split_types as _gdn_ragged_split_types,
)
from flagmega.passes.auto_distributed._providers_norm import (
    NormStatsCandidateProvider as NormStatsCandidateProvider,
    NormApplyCandidateProvider as NormApplyCandidateProvider,
    GatedNormApplyCandidateProvider as GatedNormApplyCandidateProvider,
    BindNormStatsCandidateProvider as BindNormStatsCandidateProvider,
    AddNormStatsCandidateProvider as AddNormStatsCandidateProvider,
)

from flagmega.passes.auto_distributed._providers_moe import (
    RoutedBankGateUpCandidateProvider as RoutedBankGateUpCandidateProvider,
    RoutedBankDownCandidateProvider as RoutedBankDownCandidateProvider,
    GatedBlockScaledMatMulCandidateProvider as GatedBlockScaledMatMulCandidateProvider,
    SparseExpertsGateUpCandidateProvider as SparseExpertsGateUpCandidateProvider,
    SparseExpertsDownCandidateProvider as SparseExpertsDownCandidateProvider,
    SparseExpertsDispatchCandidateProvider as SparseExpertsDispatchCandidateProvider,
    PartitionedSparseExpertsDownCandidateProvider as PartitionedSparseExpertsDownCandidateProvider,
    SparseExpertsCombineCandidateProvider as SparseExpertsCombineCandidateProvider,
)


__all__ = [
    "BinaryCandidateProvider",
    "BroadcastCandidateProvider",
    "EmbeddingCandidateProvider",
    "GdnConvolutionCandidateProvider",
    "GdnRecurrentCandidateProvider",
    "MatMulCandidateProvider",
    "MatMulGluCandidateProvider",
]
