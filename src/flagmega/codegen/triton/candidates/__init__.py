# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed Triton candidate-family providers."""

from flagmega.codegen.triton.candidates.norm.rms_norm import RmsNormCandidateProvider
from flagmega.codegen.triton.candidates.quantized.block_scaled import (
    BlockFp8CandidateProvider,
    GatedBlockFp8CandidateProvider,
    MatmulGluCandidateProvider,
)
from flagmega.codegen.triton.candidates.quantized.swiglu_block_scaled_matmul import (
    SwigluBlockScaledMatMulCandidateProvider,
)
from flagmega.codegen.triton.candidates.recurrent.kda import KdaCandidateProvider
from flagmega.codegen.triton.candidates.residual.gated_residual_inject import GatedResidualInjectCandidateProvider
from flagmega.codegen.triton.candidates.residual.hyper_connections import (
    HcPreCandidateProvider,
    HyperInjectCandidateProvider,
)
from flagmega.codegen.triton.candidates.residual.mhc import MhcCandidateProvider
from flagmega.codegen.triton.candidates.sampling.greedy_sample import GreedySampleCandidateProvider
from flagmega.codegen.triton.catalogs.attention.mla import NvidiaMlaProjectionSemanticTIRCandidateProvider
from flagmega.codegen.triton.catalogs.matmul.partitioned_linear import PartitionedLinearCandidateProvider
from flagmega.codegen.triton.catalogs.quantized.partitioned_block_scaled_linear import (
    PartitionedBlockScaledLinearCandidateProvider,
)
from flagmega.codegen.triton.catalogs.recurrent.kda_input_projection import KdaInputProjectionCandidateProvider
from flagmega.codegen.triton.families.conv1d import PleCandidateProvider
from flagmega.codegen.triton.families.distributed import DistributedBoxingCandidateProvider
from flagmega.codegen.triton.families.elementwise import ElementwiseCandidateProvider
from flagmega.codegen.triton.families.embedding import EmbeddingCandidateProvider
from flagmega.codegen.triton.families.kv_cache import QKVRoPEWithCacheSemanticTIRCandidateProvider
from flagmega.codegen.triton.families.layout import TensorTransformCandidateProvider
from flagmega.codegen.triton.families.matmul import DenseMatmulCandidateProvider
from flagmega.codegen.triton.families.moe_route import GroupRoutesCandidateProvider, StagedRoutingCandidateProvider
from flagmega.codegen.triton.families.recurrent import GdnCandidateProvider
from flagmega.codegen.triton.families.reduce import ReductionCandidateProvider

from .attention.attention_primitives import AttentionPrimitiveSemanticTIRCandidateProvider
from .attention.paged_attention_split import (
    OrdinaryPagedAttentionCandidateProvider,
    PagedAttentionSplitSemanticTIRCandidateProvider,
)
from .core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    TritonCandidateProvider,
    TritonCandidateProviderRegistry,
)
from .matmul.dense_matmul_glu import DenseMatmulGluCandidateProvider
from .matmul.dense_norm_stats import MatMulNormStatsCandidateProvider
from .matmul.interleaved_projection import InterleavedProjectionCandidateProvider
from .matmul.packed_qkv import PackedQKVSemanticTIRCandidateProvider
from .matmul.partial_rms_packed_dense_matmul_glu import PartialRmsPackedDenseMatmulGluCandidateProvider
from .matmul.rms_packed_dense_matmul_glu import RmsPackedDenseMatmulGluCandidateProvider
from .matmul.split_k_dense_glu import SplitKDenseGluCandidateProvider
from .moe.fp32_router_logits import Fp32RouterLogitsCandidateProvider
from .moe.quantized_decode import QuantizedMoeDecodeCandidateProvider
from .moe.routed_bank_down import RoutedBankDownCandidateProvider
from .moe.routed_bank_gate_up import RoutedBankGateUpCandidateProvider
from .moe.routed_experts import RoutedExpertsCandidateProvider
from .moe.sparse_experts import SparseExpertsCandidateProvider
from .norm.add_norm_stats import AddNormStatsCandidateProvider
from .norm.gather_reduce_add_norm_apply import (
    GatherReduceAddNormApplyCandidateProvider,
)
from .norm.gather_reduce_norm_apply import (
    GatherReduceNormApplySemanticTIRCandidateProvider,
)
from .norm.normalization import (
    GatedNormApplyCandidateProvider,
    NormApplyCandidateProvider,
    NormStatsCandidateProvider,
)
from .norm.vectorized_add_norm_stats import VectorizedAddNormStatsCandidateProvider
from .recurrent.delta_rule import DeltaRuleCandidateProvider
from .recurrent.hc_gate_scale import HcGateScaleCandidateProvider
from .recurrent.ple import PlePrefillCandidateProvider
from .residual.token_rows import TokenRowsCandidateProvider
from .tensor.static_tensor import StaticTensorCandidateProvider


def default_triton_candidate_registry(
    *, add_norm_stats_provider: TritonCandidateProvider | None = None,
    norm_stats_provider: TritonCandidateProvider | None = None,
    norm_apply_provider: TritonCandidateProvider | None = None,
) -> TritonCandidateProviderRegistry:
    from flagmega.codegen.triton.catalogs.matmul.platforms.nvidia.sm90.pdl_gemv import Sm90PdlGemvCandidateProvider

    registry = TritonCandidateProviderRegistry()
    attention_primitives = AttentionPrimitiveSemanticTIRCandidateProvider()
    attention_primitives.op_names -= PlePrefillCandidateProvider.op_names
    for provider in (
            ElementwiseCandidateProvider(),
            TensorTransformCandidateProvider(),
            ReductionCandidateProvider(),
            StaticTensorCandidateProvider(),
            KdaCandidateProvider(),
            KdaInputProjectionCandidateProvider(),
            PartitionedLinearCandidateProvider(),
            PartitionedBlockScaledLinearCandidateProvider(),
            MhcCandidateProvider(),
            StagedRoutingCandidateProvider(),
            RoutedBankGateUpCandidateProvider(),
            RoutedBankDownCandidateProvider(),
            DeltaRuleCandidateProvider(),
            SparseExpertsCandidateProvider(),
            Fp32RouterLogitsCandidateProvider(),
            BlockFp8CandidateProvider(),
            GatedBlockFp8CandidateProvider(),
            HcPreCandidateProvider(),
            HyperInjectCandidateProvider(),
            TokenRowsCandidateProvider(),
            GroupRoutesCandidateProvider(),
            SwigluBlockScaledMatMulCandidateProvider(),
            GatedResidualInjectCandidateProvider(),
            InterleavedProjectionCandidateProvider(),
            MatmulGluCandidateProvider(),
            DenseMatmulGluCandidateProvider(),
            Sm90PdlGemvCandidateProvider(),
            RmsPackedDenseMatmulGluCandidateProvider(),
            PartialRmsPackedDenseMatmulGluCandidateProvider(),
            SplitKDenseGluCandidateProvider(),
            EmbeddingCandidateProvider(),
            GreedySampleCandidateProvider(),
            RoutedExpertsCandidateProvider(),
            RmsNormCandidateProvider(),
            norm_stats_provider or NormStatsCandidateProvider(),
            norm_apply_provider or NormApplyCandidateProvider(),
            GatedNormApplyCandidateProvider(),
            PackedQKVSemanticTIRCandidateProvider(),
            PagedAttentionSplitSemanticTIRCandidateProvider(),
            OrdinaryPagedAttentionCandidateProvider(),
            attention_primitives,
            PlePrefillCandidateProvider(),
            NvidiaMlaProjectionSemanticTIRCandidateProvider(),
            QKVRoPEWithCacheSemanticTIRCandidateProvider(),
            GatherReduceNormApplySemanticTIRCandidateProvider(),
            GatherReduceAddNormApplyCandidateProvider(),
            DenseMatmulCandidateProvider(),
            MatMulNormStatsCandidateProvider(),
            add_norm_stats_provider or AddNormStatsCandidateProvider(),
            VectorizedAddNormStatsCandidateProvider(),
            GdnCandidateProvider(),
            HcGateScaleCandidateProvider(),
            PleCandidateProvider(),
            QuantizedMoeDecodeCandidateProvider(),
            DistributedBoxingCandidateProvider(),
    ):
        registry.add(provider)
    return registry


__all__ = [
    "DeltaRuleCandidateProvider",
    "SparseExpertsCandidateProvider",
    "Fp32RouterLogitsCandidateProvider",
    "ReductionCandidateProvider",
    "TensorTransformCandidateProvider",
    "BlockFp8CandidateProvider",
    "InterleavedProjectionCandidateProvider",
    "AttentionPrimitiveSemanticTIRCandidateProvider",
    "DenseMatmulCandidateProvider",
    "MatMulNormStatsCandidateProvider",
    "AddNormStatsCandidateProvider",
    "GatherReduceAddNormApplyCandidateProvider",
    "DenseMatmulGluCandidateProvider",
    "RmsPackedDenseMatmulGluCandidateProvider",
    "PartialRmsPackedDenseMatmulGluCandidateProvider",
    "ElementwiseCandidateProvider",
    "DistributedBoxingCandidateProvider",
    "EmbeddingCandidateProvider",
    "GdnCandidateProvider",
    "GreedySampleCandidateProvider",
    "RoutedExpertsCandidateProvider",
    "MatmulGluCandidateProvider",
    "MhcCandidateProvider",
    "HcGateScaleCandidateProvider",
    "PleCandidateProvider",
    "QuantizedMoeDecodeCandidateProvider",
    "GatedNormApplyCandidateProvider",
    "NormApplyCandidateProvider",
    "NormStatsCandidateProvider",
    "PackedQKVSemanticTIRCandidateProvider",
    "PagedAttentionSplitSemanticTIRCandidateProvider",
    "QKVRoPEWithCacheSemanticTIRCandidateProvider",
    "GatherReduceNormApplySemanticTIRCandidateProvider",
    "RmsNormCandidateProvider",
    "TritonCandidateContext",
    "TritonCandidateProposal",
    "TritonCandidateProvider",
    "TritonCandidateProviderRegistry",
    "default_triton_candidate_registry",
]
