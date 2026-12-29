# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CP-SAT candidate graph and extractor for AutoDistributed."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.core.constants import ConstnessAnalysis
from flagmega.compiler.core.passes.distributed.cost.operation_cost import DistributedOperationCostModel
from flagmega.compiler.core.passes.distributed.cost.reshard_cost import DistributedReshardCostModel
from flagmega.compiler.core.passes.distributed.materialize.realization import DistributedReshardRealizationPolicy
from flagmega.compiler.core.passes.distributed.materialize.realization_analysis import ReshardRealizationAnalysis
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import _broadcast_bank_ref as _broadcast_bank_ref
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import _interface_type as _interface_type
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import (
    _lock_constant_candidates,
    _node_distribution_candidates,
)
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import (
    _provider_candidates as _provider_candidates,
)
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import (
    source_kind_for_node as source_kind_for_node,
)
from flagmega.compiler.core.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateProviderRegistry,
)
from flagmega.compiler.core.passes.distributed.search.problem import CandidateBucket as CandidateBucket
from flagmega.compiler.core.passes.distributed.search.problem import ReshardSite as ReshardSite
from flagmega.compiler.core.passes.distributed.search.problem import SearchGraph as SearchGraph
from flagmega.compiler.core.passes.distributed.search.problem import SearchResult as SearchResult
from flagmega.compiler.core.passes.distributed.search.reshard_sites import (
    _collect_boundary_reshard_sites,
    _collect_operand_reshard_sites,
    _infer_function_parameter_kinds,
)
from flagmega.compiler.core.passes.distributed.search.reshard_sites import (
    _realized_reshard_plan_cost as _realized_reshard_plan_cost,
)
from flagmega.compiler.core.passes.distributed.search.reshard_sites import _reshard_plans as _reshard_plans
from flagmega.compiler.core.passes.distributed.search.reshard_sites import function_boundary_id as function_boundary_id
from flagmega.compiler.core.passes.distributed.search.reshard_sites import function_output_type as function_output_type
from flagmega.compiler.core.passes.distributed.search.search_dump import graph_dot as graph_dot
from flagmega.compiler.core.passes.distributed.search.solve import solve_search_graph as solve_search_graph
from flagmega.compiler.core.passes.distributed.search.solver_objective import (
    _require_cp_sat_int64 as _require_cp_sat_int64,
)
from flagmega.compiler.core.passes.distributed.search.solver_objective import (
    _solve_distribution_model as _solve_distribution_model,
)
from flagmega.compiler.core.passes.functions import static_function_invocation_counts, static_node_invocation_counts
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Placement
from flagmega.ir.schemas.shape_bucket import module_dimension_variables
from flagmega.ir.types.chip_sharding import ChipShardingSignature
from flagmega.ir.types.dim_cost import interval_cost_point
from flagmega.ir.types.dim_expr import dim_variable_bounds


def build_search_graph(
    module: IRModule,
    placement: Placement,
    registry: DistributedCandidateProviderRegistry,
    realization_policy: DistributedReshardRealizationPolicy,
    reshard_cost_model: DistributedReshardCostModel | None = None,
    operation_cost_model: DistributedOperationCostModel | None = None,
    *,
    fixed_selections: Mapping[str, str] | None = None,
    locked_constant_chip_sbps: Mapping[str, ChipShardingSignature] | None = None,
) -> SearchGraph:
    """Build the full candidate surface and adapters allowed by hard choices.

    A graph constructed with fixed choices must be solved under at least those
    same choices. Proposal generation continues to use the unconstrained graph.
    """
    declared_costs = module.metadata.get("shape_bucket_binding", {}).get("cost_bindings", {})
    cost_bindings = {
        name: interval_cost_point(low, high)
        for name, (low, high) in dim_variable_bounds(module_dimension_variables(module)).items()
        if low is not None and high is not None
    }
    cost_bindings.update(declared_costs)
    operation_cost_model = operation_cost_model or DistributedOperationCostModel()
    reshard_cost_model = reshard_cost_model or DistributedReshardCostModel()
    if cost_bindings:
        operation_cost_model = replace(operation_cost_model, dim_bindings=cost_bindings)
        reshard_cost_model = replace(reshard_cost_model, dim_bindings=operation_cost_model.dim_bindings)
    buckets: list[CandidateBucket] = []
    reshard_memo = {}
    type_inference_memo = {}
    realization_analysis = ReshardRealizationAnalysis(realization_policy)

    def reshard_plans(source, target, policy, source_kind, usage):
        key = (source, target, source_kind, usage)
        if key not in reshard_memo:
            reshard_memo[key] = _reshard_plans(source, target, realization_analysis, source_kind, usage)
        return reshard_memo[key]
    function_invocations = static_function_invocation_counts(module)
    node_invocations = static_node_invocation_counts(module)
    available: dict[str, tuple[DistributedCandidate, ...]] = {}
    constant_ids = ConstnessAnalysis.analyze(module).constants
    function_parameter_kinds = _infer_function_parameter_kinds(module)
    for node in module.nodes:
        from flagmega.ir.schemas.execution_mesh import effective_execution_mesh, placement_for_execution_mesh
        node_placement = placement_for_execution_mesh(placement, effective_execution_mesh(module, node))
        input_candidates = tuple(
            tuple(candidate.return_type for candidate in available[input_id])
            for input_id in node.inputs
        )
        candidates, executable = _node_distribution_candidates(
            node,
            module,
            placement,
            available,
            registry,
            input_candidates,
            function_parameter_kinds,
            node_placement,
            reshard_cost_model,
            operation_cost_model,
            type_inference_memo,
        )
        if not candidates:
            raise IRVerificationError(
                f"AutoDistributed produced no candidates for {node.id!r}.", stage=module.stage, node_id=node.id)
        available[node.id] = candidates
        buckets.append(CandidateBucket(node.id, candidates, executable))
    # Close operation-owned forward and reverse type relations before forming
    # reshard sites. Structural tuple demands remain field-wise, avoiding an
    # arbitrary Cartesian product of layouts unrelated to a consumer.
    from flagmega.compiler.core.passes.distributed.search.propagation import complete_candidate_relations
    buckets = list(complete_candidate_relations(
        module, tuple(buckets), placement, registry, reshard_cost_model,
        operation_cost_model, type_inference_memo))
    from flagmega.compiler.core.passes.distributed.search.loops import add_binding_candidates
    from flagmega.ir.core.region import is_region
    buckets = add_binding_candidates(module, buckets)
    from flagmega.compiler.core.passes.distributed.materialize.call_boundaries import (
        add_call_boundary_candidates,
        call_output_edges,
        call_output_type,
        eligible_sharded_callees,
    )
    sharded_callees = eligible_sharded_callees(module, placement)
    if sharded_callees:
        buckets = add_call_boundary_candidates(
            module, buckets, placement, constant_ids, function_parameter_kinds, registry.split_candidate_provider,
        )
        # Project tuple results and propagate the new parameter and call layouts
        # through the same operation-owned relations as ordinary DAG edges.
        buckets = complete_candidate_relations(
            module, tuple(buckets), placement, registry, reshard_cost_model,
            operation_cost_model, type_inference_memo)
    if locked_constant_chip_sbps is not None:
        buckets = _lock_constant_candidates(module, buckets, locked_constant_chip_sbps)
    bucket_map = {bucket.node_id: bucket for bucket in buckets}
    from flagmega.compiler.core.passes.distributed.search.search_domains import fixed_candidate_domains
    fixed = dict(fixed_selections or {})
    domains = fixed_candidate_domains(bucket_map, fixed, stage=module.stage)
    sites: list[ReshardSite] = []
    _collect_operand_reshard_sites(
        module, bucket_map, domains, reshard_plans, realization_policy, sites, node_invocations
    )
    # A Yield targets the body's selected iter argument, not a DAG input of
    # the loop. Shared bodies have one backedge ABI and one physical adapter.
    _collect_boundary_reshard_sites(
        module,
        bucket_map,
        domains,
        reshard_plans,
        realization_policy,
        sites,
        node_invocations,
        call_output_edges,
        sharded_callees,
        call_output_type,
        function_invocations,
        is_region,
        placement,
    )
    graph = SearchGraph(
        module,
        placement,
        tuple(buckets),
        tuple(sites),
        realization_policy,
        node_invocations,
        constant_ids,
        reshard_cost_model,
        operation_cost_model,
        tuple(sorted(fixed.items())),
    )
    # Keep planning's exact type/ownership proofs for costing and extraction.
    # Replacing/reconstructing a graph creates a fresh analysis snapshot.
    object.__setattr__(graph, "realization_analysis", realization_analysis)
    return graph


__all__ = [
    "CandidateBucket",
    "ReshardSite",
    "SearchGraph",
    "SearchResult",
    "build_search_graph",
    "function_boundary_id",
    "function_output_type",
    "graph_dot",
    "solve_search_graph",
    "source_kind_for_node",
]
