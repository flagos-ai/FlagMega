# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoDistribution policy parameterized by target topology."""

from __future__ import annotations

from flagmega.compiler.passes.distributed.materialize.realization import (
    DistributedReshardRealizationPolicy,
    FttDistributedReshardRealizationPolicy,
)
from flagmega.compiler.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.compiler.passes.distributed.providers.registry import (
    BinaryCandidateProvider,
    BroadcastCandidateProvider,
    EmbeddingCandidateProvider,
    GdnConvolutionCandidateProvider,
    GdnRecurrentCandidateProvider,
    MatMulCandidateProvider,
)
from flagmega.compiler.passes.distributed.providers.sampling import GreedySampleCandidateProvider
from flagmega.compiler.passes.distributed.search.candidates import DistributedCandidateProviderRegistry
from flagmega.compiler.passes.distributed.search.split_candidates import ContiguousDistributedSplitCandidateProvider
from flagmega.compiler.passes.distributed.vector_layout.compute import _peel_vector_operand as _peel_vector_operand
from flagmega.compiler.passes.distributed.vector_layout.contracts import (
    lower_vectorization_contracts as lower_vectorization_contracts,
)
from flagmega.ir import IRModule, Placement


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
        registry.add(BinaryCandidateProvider())
        registry.add(EmbeddingCandidateProvider())
        registry.add(GreedySampleCandidateProvider())
        registry.add(GdnConvolutionCandidateProvider())
        registry.add(GdnRecurrentCandidateProvider())
        registry.add(
            TypeInferenceCandidateProvider(
                frozenset({
                    "tensors.cast",
                    "tensors.pad",
                    "tensors.permute",
                    "tensors.slice_to_shape",
                    "math.div",
                    "math.clamp",
                    "math.exp",
                    "math.sigmoid",
                    "math.signed_root_sigmoid",
                    "math.scale",
                    "math.silu",
                    "nn.elu",
                    "math.reduce_sum",
                    "math.vectorized_unary",
                    "nn.softmax",
                    "nn.l2_normalization",
                    "nn.gdn_state_slice",
                    "nn.rms_norm",
                    "nn.paged_attention",
                    "nn.update_paged_attention_kv_cache",
                    "tensors.bitcast",
                    "tensors.broadcast_to",
                    "tensors.concat",
                    "tensors.gather",
                    "tensors.slice",
                    "tensors.top_k",
                    "tensors.reshape",
                    "tensors.repack",
                })))

        registry.add(BroadcastCandidateProvider(frozenset({
            "nn.conv2d",
            "nn.dynamic_conv",
            "nn.layer_norm",
            "nn.rope",
            "nn.rotary_embedding",
            "nn.scaled_dot_product_attention",
            "nn.sparse_index_select",
            "nn.moe_route",
            "nn.grouped_matmul",
            "nn.moe_combine",
            "mem.bank_resolve",
            "mem.bank_stage_async",
            "mem.bank_wait",
            "tensors.quantize",
        })))

    def reshard_realization_policy(self) -> DistributedReshardRealizationPolicy:
        return self._reshard_realization_policy


__all__ = ["FttDistributionPolicy", "lower_vectorization_contracts"]
