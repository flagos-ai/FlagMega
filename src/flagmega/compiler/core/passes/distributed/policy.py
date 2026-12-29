# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FTT AutoDistribution policy parameterized by target topology and OpTraits."""

from __future__ import annotations

from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardRealizationPolicy,
    FttDistributedReshardRealizationPolicy,
)
from flagmega.compiler.core.passes.distributed.providers.core import TypeInferenceCandidateProvider
from flagmega.compiler.core.passes.distributed.providers.elementwise import BroadcastCandidateProvider
from flagmega.compiler.core.passes.distributed.providers.registry import registered_distributed_providers
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidateProviderRegistry
from flagmega.compiler.core.passes.distributed.search.split_candidates import (
    ContiguousDistributedSplitCandidateProvider,
)
from flagmega.compiler.core.passes.distributed.vector_layout.compute import _peel_vector_operand as _peel_vector_operand
from flagmega.compiler.core.passes.distributed.vector_layout.contracts import (
    lower_vectorization_contracts as lower_vectorization_contracts,
)
from flagmega.ir import IRModule, Placement
from flagmega.ir.ops.core import definitions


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
        from flagmega.compiler.ops import ensure_distributed_providers_loaded

        ensure_distributed_providers_loaded()
        registry.set_split_candidate_provider(self._split_candidate_provider)
        for factory in registered_distributed_providers():
            registry.add(factory())
        all_defs = tuple(definitions())
        type_inference_ops = frozenset(
            definition.op_name
            for definition in all_defs
            if definition.distribution_strategy == "type_inference"
        )
        broadcast_ops = frozenset(
            definition.op_name
            for definition in all_defs
            if definition.distribution_strategy == "broadcast"
        )
        if type_inference_ops:
            registry.add(TypeInferenceCandidateProvider(type_inference_ops))
        if broadcast_ops:
            registry.add(BroadcastCandidateProvider(broadcast_ops))

    def reshard_realization_policy(self) -> DistributedReshardRealizationPolicy:
        return self._reshard_realization_policy


__all__ = ["FttDistributionPolicy", "lower_vectorization_contracts"]
