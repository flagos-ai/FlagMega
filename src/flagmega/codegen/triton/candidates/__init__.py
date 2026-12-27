# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reviewed Triton candidate-family providers."""

from flagmega.codegen.triton.candidates.sampling.greedy_sample import GreedySampleCandidateProvider
from flagmega.codegen.triton.families.attention import AttentionPrimitiveSemanticTIRCandidateProvider
from flagmega.codegen.triton.families.distributed import DistributedBoxingCandidateProvider
from flagmega.codegen.triton.families.elementwise import ElementwiseCandidateProvider
from flagmega.codegen.triton.families.embedding import EmbeddingCandidateProvider
from flagmega.codegen.triton.families.fused_blocks import (
    Conv2dCandidateProvider,
    FusedRegionCandidateProvider,
)
from flagmega.codegen.triton.families.layout import TensorTransformCandidateProvider
from flagmega.codegen.triton.families.matmul import DenseMatmulCandidateProvider
from flagmega.codegen.triton.families.moe import MoeCandidateProvider
from flagmega.codegen.triton.families.norm import LayerNormCandidateProvider, RmsNormCandidateProvider
from flagmega.codegen.triton.families.recurrent import GdnCandidateProvider
from flagmega.codegen.triton.families.reduce import ReductionCandidateProvider
from flagmega.codegen.triton.families.sparse_attention import SparseIndexCandidateProvider

from .core import (
    TritonCandidateContext as TritonCandidateContext,
)
from .core import (
    TritonCandidateProposal as TritonCandidateProposal,
)
from .core import (
    TritonCandidateProvider as TritonCandidateProvider,
)
from .core import (
    TritonCandidateProviderRegistry,
)


def default_triton_candidate_registry() -> TritonCandidateProviderRegistry:

    registry = TritonCandidateProviderRegistry()
    for provider in (
            ElementwiseCandidateProvider(),
            TensorTransformCandidateProvider(),
            ReductionCandidateProvider(),
            EmbeddingCandidateProvider(),
            GreedySampleCandidateProvider(),
            RmsNormCandidateProvider(),
            LayerNormCandidateProvider(),
            AttentionPrimitiveSemanticTIRCandidateProvider(),
            Conv2dCandidateProvider(),
            FusedRegionCandidateProvider(),
            SparseIndexCandidateProvider(),
            DenseMatmulCandidateProvider(),
            MoeCandidateProvider(),
            GdnCandidateProvider(),
            DistributedBoxingCandidateProvider(),
    ):
        registry.add(provider)
    return registry
