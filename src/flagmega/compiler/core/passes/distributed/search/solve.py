# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Solve the distribution problem and extract selected candidates."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING

from flagmega.compiler.core.diagnostics import DumpScope
from flagmega.compiler.core.passes.distributed.cost.publication_cost import shared_publication
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidate
from flagmega.compiler.core.passes.distributed.search.problem import SearchResult
from flagmega.compiler.core.passes.distributed.search.reshard_sites import _realized_reshard_plan_cost
from flagmega.compiler.core.passes.distributed.search.search_dump import _dump_search
from flagmega.compiler.core.passes.distributed.search.solver_objective import (
    _add_abi_solver_constraints,
    _add_operand_objective,
    _bind_solver_objective,
    _build_candidate_objective,
    _build_candidate_variables,
    _solve_distribution_model,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import BlockCyclicSplit, DistributedType, IRType, SBPSplit, TupleType

if TYPE_CHECKING:
    from flagmega.compiler.core.passes.distributed.search.problem import ReshardSite, SearchGraph


def solve_search_graph(
    graph: SearchGraph,
    *,
    fixed_selections: Mapping[str, str] | None = None,
    dump_subdirectory: str | None = None,
) -> SearchResult:
    fixed = dict(fixed_selections or {})
    if any(fixed.get(name) != candidate for name, candidate in graph.construction_fixed_selections):
        raise IRVerificationError(
            "AutoDistributed solve cannot relax graph construction fixed selections; rebuild the graph.",
            stage=graph.module.stage,
        )
    cp_model = _load_cp_model()
    model = cp_model.CpModel()
    bucket_map = graph.bucket_map
    site_map = {site.indexed_key: site for site in graph.reshard_sites}
    from flagmega.compiler.core.passes.distributed.search.search_domains import propagate_domains
    domains = propagate_domains(graph, fixed, site_map)
    variables = _build_candidate_variables(graph, domains, bucket_map, model, cp_model)

    (
        objective_terms,
        objective_weights,
        simplicity_weights,
        offline_variant_buckets,
        simplicity_scale,
        fusion_variables,
        runtime_invocations,
    ) = _build_candidate_objective(graph, domains, variables, model)

    # Index producer candidates by return type, and by reshard-site edge, once.
    # The producer/consumer compatibility constraints below otherwise re-scan
    # every producer candidate for every consumer-candidate/input edge, which is
    # quadratic in a node's candidate count -- the dominant cost for graphs with
    # many distribution candidates (e.g. multi-token prefill). The lookups below
    # reproduce the exact same compatible sets, in the same ascending order.
    producers_by_return_type: dict[str, dict[object, list[int]]] = {}
    for bucket in graph.buckets:
        by_type: dict[object, list[int]] = {}
        for producer_index in sorted(domains[bucket.node_id]):
            by_type.setdefault(
                bucket.candidates[producer_index].return_type, []
            ).append(producer_index)
        producers_by_return_type[bucket.node_id] = by_type
    reshard_producers: dict[tuple[object, object, int, int], list[int]] = {}
    for producer_id, producer_index, consumer_id, consumer_index, input_index in site_map:
        if producer_index in domains[producer_id]:
            reshard_producers.setdefault(
                (producer_id, consumer_id, consumer_index, input_index), []
            ).append(producer_index)
    from flagmega.compiler.core.passes.distributed.search.search_relations import add_reshard_relations
    # Feasibility needs candidate compatibility and fusion constraints, while
    # path prices/publication choices are auxiliary optimization variables.
    candidate_model = cp_model.CpModel()
    candidate_model.Proto().CopyFrom(model.Proto())
    plan_variables, independent_paths, edge_costs, publications, view_publications = add_reshard_relations(
        model, graph, domains, variables)
    objective_terms.extend(edge_costs)
    objective_weights.extend((1,) * len(edge_costs))
    simplicity_weights.extend((0,) * len(edge_costs))
    # Carry the existing layout through a zero-copy view when publication
    # has the same runtime cost at the reader.
    objective_terms.extend(view_publications)
    objective_weights.extend((0,) * len(view_publications))
    simplicity_weights.extend((simplicity_scale,) * len(view_publications))

    _add_operand_objective(
        graph,
        bucket_map,
        domains,
        variables,
        producers_by_return_type,
        reshard_producers,
        model,
        candidate_model,
        plan_variables,
        publications,
        objective_terms,
        objective_weights,
        simplicity_weights,
    )

    _add_abi_solver_constraints(model, candidate_model, graph, domains, variables, site_map, bucket_map)

    # Keep the analytic/agent supplied objective primary.  When it cannot
    # distinguish two complete plans, prefer the simpler contiguous storage
    # contract deterministically.  Block-cyclic candidates stay in the graph
    # and remain selectable by editing the checkpoint or supplying stronger
    # objective evidence; this is a default tie-break, not target legality.
    maximum_simplicity = sum(
        max(
            _candidate_distribution_complexity(candidate)
            for candidate in bucket.candidates
        )
        for bucket in graph.buckets
    )
    primary_scale = (maximum_simplicity + len(view_publications)) * simplicity_scale + offline_variant_buckets + 1
    objective_coefficients: list[int] = []
    _bind_solver_objective(
        objective_weights,
        simplicity_weights,
        primary_scale,
        objective_terms,
        objective_coefficients,
        model,
        graph,
        candidate_model,
    )
    solver, status_value = _solve_distribution_model(cp_model, model, graph)
    status = solver.StatusName(status_value)
    selected = {
        bucket.node_id: next(
            candidate
            for index, candidate in enumerate(bucket.candidates)
            if index in domains[bucket.node_id] and solver.BooleanValue(variables[(bucket.node_id, index)])
        )
        for bucket in graph.buckets
    }
    selected_indexes = {
        bucket.node_id: next(
            index for index, _ in enumerate(bucket.candidates)
            if index in domains[bucket.node_id] and solver.BooleanValue(variables[(bucket.node_id, index)])
        )
        for bucket in graph.buckets
    }
    selected_reshards, primary_objective, selected_fusions = _realize_selected_plans(
        graph,
        selected_indexes,
        solver,
        plan_variables,
        independent_paths,
        runtime_invocations,
        selected,
        fusion_variables,
    )
    result = SearchResult(
        graph,
        selected,
        selected_reshards,
        primary_objective,
        status,
        selected_fusions,
    )
    if dump_subdirectory is None:
        _dump_search(result)
    else:
        with DumpScope(dump_subdirectory):
            _dump_search(result)
    return result


def _realize_selected_plans(
    graph, selected_indexes, solver, plan_variables, independent_paths, runtime_invocations, selected, fusion_variables
):
    selected_reshards = {}
    selected_reshard_sites: dict[
        tuple[str, str, int], ReshardSite
    ] = {}
    for site in graph.reshard_sites:
        if selected_indexes[site.producer_id] != site.producer_index:
            continue
        if site.consumer_index is not None and selected_indexes[site.consumer_id] != site.consumer_index:
            continue
        for plan_index, plan in enumerate(site.plans):
            choice = solver.Value(plan_variables[site.key]) if site.key in plan_variables else 0
            selected_path = independent_paths[(site.key, site.producer_index, site.consumer_index)][choice]
            if selected_path == plan_index:
                selected_reshards[site.key] = plan
                selected_reshard_sites[site.key] = site
                break
    primary_objective = sum(
        candidate.operation_cost * runtime_invocations[node_id]
        for node_id, candidate in selected.items()
    )
    selected_fusions = tuple(graph.fusions[index] for index, variable in fusion_variables.items()
                             if solver.BooleanValue(variable))
    primary_objective += sum((fusion.operation_cost - fusion.standalone_cost) * fusion.invocation_count
                             for fusion in selected_fusions)
    selected_publications = set()
    for key, plan in selected_reshards.items():
        site = selected_reshard_sites[key]
        cost = _realized_reshard_plan_cost(graph, site, selected[site.producer_id].return_type, plan)
        shared = shared_publication(graph, site, plan)
        if shared is not None:
            if shared[0] in selected_publications:
                cost -= shared[1]
            selected_publications.add(shared[0])
        primary_objective += cost * site.invocation_count
    return selected_reshards, primary_objective, selected_fusions


def _candidate_distribution_complexity(candidate: DistributedCandidate) -> int:
    """Count non-contiguous split stages in one candidate's storage ABI."""

    return sum(
        _type_distribution_complexity(value)
        for value in (candidate.return_type, *candidate.input_types)
    )


def _type_distribution_complexity(value: IRType) -> int:
    if isinstance(value, TupleType):
        return sum(_type_distribution_complexity(field) for field in value.fields)
    if not isinstance(value, DistributedType):
        return 0
    return sum(
        1
        for policy in value.axis_policies
        if isinstance(policy, SBPSplit)
        for stage in policy.stages
        if isinstance(stage.distribution, BlockCyclicSplit)
    )


def _load_cp_model():
    try:
        from ortools.sat.python import cp_model
    except ImportError as error:
        raise RuntimeError(
            "FlagMega AutoDistributed requires OR-Tools CP-SAT; install ortools==9.10.4067.") from error
    return cp_model


def _positive_env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


def _positive_env_int(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default
