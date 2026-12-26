# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoDistribution policy parameterized by target topology."""

from __future__ import annotations

from flagmega.ir import IRModule, Placement
from flagmega.passes.distributed.materialize.realization import (
    DistributedReshardRealizationPolicy,
    FttDistributedReshardRealizationPolicy,
)
from flagmega.passes.distributed.providers.attention import (
    QKVRoPEWithCacheCandidateProvider,
    RaggedPagedAttentionCandidateProvider,
    RoPECandidateProvider,
)
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.passes.distributed.providers.moe import (
    GatedBlockScaledMatMulCandidateProvider,
    PartitionedSparseExpertsDownCandidateProvider,
    RoutedBankDownCandidateProvider,
    RoutedBankGateUpCandidateProvider,
    SparseExpertsCombineCandidateProvider,
    SparseExpertsDispatchCandidateProvider,
    SparseExpertsDownCandidateProvider,
    SparseExpertsGateUpCandidateProvider,
)
from flagmega.passes.distributed.providers.registry import (
    BinaryCandidateProvider,
    BroadcastCandidateProvider,
    EmbeddingCandidateProvider,
    GdnConvolutionCandidateProvider,
    GdnRecurrentCandidateProvider,
    MatMulCandidateProvider,
    MatMulGluCandidateProvider,
)
from flagmega.passes.distributed.providers.sampling import GreedySampleCandidateProvider
from flagmega.passes.distributed.search.candidates import DistributedCandidateProviderRegistry
from flagmega.passes.distributed.search.split_candidates import ContiguousDistributedSplitCandidateProvider
from flagmega.passes.distributed.vector_layout.compute import _peel_vector_operand as _peel_vector_operand
from flagmega.passes.distributed.vector_layout.contracts import (
    lower_vectorization_contracts as lower_vectorization_contracts,
)


class FttDistributionPolicy:
    """FTT providers and realization over target-supplied physical meshes."""

    def __init__(
        self,
        placements: tuple[Placement, ...],
        split_candidate_provider=None,
        reshard_realization_policy: DistributedReshardRealizationPolicy | None = None,
    ) -> None:
        if not placements:
            raise ValueError("FTT AutoDistribution requires at least one placement.")
        self._placements = tuple(placements)
        self._split_candidate_provider = (
            split_candidate_provider
            or ContiguousDistributedSplitCandidateProvider()
        )
        self._reshard_realization_policy = (
            reshard_realization_policy
            or FttDistributedReshardRealizationPolicy()
        )

    @property
    def identity(self) -> str:
        placements = ";".join(
            f"{value.name}={'x'.join(str(axis) for axis in value.hierarchy)}"
            f"/{value.hierarchy_levels}"
            for value in self._placements
        )
        return (
            "ftt-auto-distributed/v11("
            f"placements={placements},"
            f"split={self._split_candidate_provider.identity})"
        )

    def placements(self, module: IRModule) -> tuple[Placement, ...]:
        del module
        return self._placements

    def register_candidate_providers(
        self,
        registry: DistributedCandidateProviderRegistry,
    ) -> None:
        registry.set_split_candidate_provider(self._split_candidate_provider)
        registry.add(MatMulCandidateProvider())
        registry.add(MatMulGluCandidateProvider())
        registry.add(GatedBlockScaledMatMulCandidateProvider())
        registry.add(RoutedBankGateUpCandidateProvider())
        registry.add(RoutedBankDownCandidateProvider())
        registry.add(SparseExpertsGateUpCandidateProvider())
        registry.add(SparseExpertsDownCandidateProvider())
        registry.add(PartitionedSparseExpertsDownCandidateProvider())
        registry.add(SparseExpertsDispatchCandidateProvider())
        registry.add(SparseExpertsCombineCandidateProvider())
        registry.add(BinaryCandidateProvider())
        registry.add(EmbeddingCandidateProvider())
        registry.add(GreedySampleCandidateProvider())
        registry.add(GdnConvolutionCandidateProvider())
        registry.add(GdnRecurrentCandidateProvider())
        registry.add(RaggedPagedAttentionCandidateProvider())
        registry.add(QKVRoPEWithCacheCandidateProvider())
        registry.add(RoPECandidateProvider())
        registry.add(
            TypeInferenceCandidateProvider(
                frozenset({
                    "tensors.cast",
                    "tensors.pad",
                    "tensors.permute",
                    "tensors.slice_to_shape",
                    "math.div",
                    "math.exp",
                    "math.sigmoid",
                    "math.signed_root_sigmoid",
                    "math.scale",
                    "math.silu",
                    "nn.elu",
                    "math.reduce_sum",
                    "math.vectorized_unary",
                    "nn.softmax",
                    "nn.interleaved_projection",
                    "nn.group_routes",
                    "nn.partitioned_linear",
                    "nn.partitioned_block_scaled_linear",
                    "nn.qsa_indexer",
                    "nn.dsa_indexer",
                    "nn.dsa_paged_attention",
                    "nn.dsa_paged_attention_gated",
                    "nn.rms_norm_rope",
                    "nn.mla_projection",
                    "nn.staged_routing",
                    "nn.quantized_moe_decode",
                    "nn.quantized_moe_shared_decode",
                    "nn.quantized_moe_packed_shared_decode",
                    "nn.routed_experts",
                    "nn.l2_normalization",
                    "nn.gdn_state_slice",
                    "nn.rms_norm",
                    "nn.update_paged_attention_kv_cache",
                    "nn.update_paged_attention_kv_cache_pair",
                    "tensors.bitcast",
                    "tensors.broadcast_to",
                    "tensors.concat",
                    "tensors.gather",
                    "tensors.slice",
                    "tensors.top_k",
                    "tensors.pack",
                    "tensors.reshape",
                    "tensors.unpack"})))
        from flagmega.ir.ops.nn.moe.routed_experts import ROUTED_STAGES

        registry.add(BroadcastCandidateProvider(frozenset({"tensors.transform_weight_storage"})))
        registry.add(BroadcastCandidateProvider(frozenset(ROUTED_STAGES)))
        registry.add(BroadcastCandidateProvider(frozenset({
            "nn.fp32_router_logits",
            # The mHC stages contract the hidden axis inside the Sinkhorn
            # normalization and reject any non-broadcast operand in their own
            # inference, so replication is the only legal layout today.
            # The qwen4 hyper-connection gate scale broadcasts both operands and
            # writes a replicated output; splits are rejected in its own inference.
            "nn.rotary_embedding",
        })))

    def reshard_realization_policy(self) -> DistributedReshardRealizationPolicy:
        return self._reshard_realization_policy


__all__ = ["FttDistributionPolicy", "lower_vectorization_contracts"]
