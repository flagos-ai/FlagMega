# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Immutable search inputs, candidate buckets, and selected layouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property

from flagmega.compiler.core.passes.distributed.cost.fusion_cost import CandidateFusion
from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.compiler.core.passes.distributed.materialize.call_boundaries import call_output_boundary_id
from flagmega.compiler.core.passes.distributed.materialize.realization import DistributedReshardRealizationPolicy
from flagmega.compiler.core.passes.distributed.materialize.realization_analysis import ReshardRealizationAnalysis
from flagmega.compiler.core.passes.distributed.materialize.reshard import DistributedReshardPlan
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidate
from flagmega.ir import IRModule, IRType, Placement


@dataclass(frozen=True)
class CandidateBucket:
    node_id: str
    candidates: tuple[DistributedCandidate, ...]
    executable: bool


@dataclass(frozen=True)
class ReshardSite:
    producer_id: str
    producer_index: int
    consumer_id: str
    consumer_index: int | None
    input_index: int
    target_type: IRType
    plans: tuple[DistributedReshardPlan, ...]
    usage: str
    invocation_count: int
    edge_kind: str = "input"

    @cached_property
    def key(self) -> tuple[str, str, int]:
        edge_consumer = (call_output_boundary_id(self.consumer_id)
                         if self.edge_kind == "call_output" else self.consumer_id)
        return self.producer_id, edge_consumer, self.input_index

    @cached_property
    def indexed_key(self) -> tuple[str, int, str, int | None, int]:
        producer, edge_consumer, index = self.key
        return producer, self.producer_index, edge_consumer, self.consumer_index, index

    @cached_property
    def id(self) -> str:
        consumer_index = "output" if self.consumer_index is None else str(self.consumer_index)
        return (
            f"{self.producer_id}_{self.producer_index}__{self.key[1]}_"
            f"{consumer_index}_{self.input_index}"
        )


@dataclass(frozen=True)
class SearchGraph:
    module: IRModule
    placement: Placement
    buckets: tuple[CandidateBucket, ...]
    reshard_sites: tuple[ReshardSite, ...]
    realization_policy: DistributedReshardRealizationPolicy
    invocation_counts: Mapping[str, int]
    constant_ids: frozenset[str] = frozenset()
    reshard_cost_model: DistributedReshardCostModel = DistributedReshardCostModel()
    operation_cost_model: DistributedOperationCostModel = DistributedOperationCostModel()
    # Adapter relations may be constructed only for these hard choices.
    # Keep the full candidate surface and bind the reduced relations to their
    # constraints so a later solve cannot silently relax them.
    construction_fixed_selections: tuple[tuple[str, str], ...] = ()
    # A graph is one immutable policy/IR snapshot. Replacing the graph resets
    # analysis caches; no type/cost decisions leak into another agent trial.
    _realized_costs: dict = field(default_factory=dict, init=False, compare=False, repr=False)
    _publication_origins: dict = field(default_factory=dict, init=False, compare=False, repr=False)

    @cached_property
    def bucket_map(self) -> dict[str, CandidateBucket]:
        return {bucket.node_id: bucket for bucket in self.buckets}

    @cached_property
    def sharded_callees(self):
        from flagmega.compiler.core.passes.distributed.materialize.call_boundaries import eligible_sharded_callees
        return eligible_sharded_callees(self.module, self.placement)

    @cached_property
    def fusions(self) -> tuple[CandidateFusion, ...]:
        return ()

    @cached_property
    def realization_analysis(self):
        return ReshardRealizationAnalysis(self.realization_policy)


@dataclass(frozen=True)
class SearchResult:
    graph: SearchGraph
    selected: Mapping[str, DistributedCandidate]
    selected_reshards: Mapping[tuple[str, str, int], DistributedReshardPlan]
    objective: int
    status: str
    fusions: tuple[CandidateFusion, ...] = ()
