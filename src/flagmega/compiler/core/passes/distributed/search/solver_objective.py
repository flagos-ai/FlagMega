# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and optimize the distribution cost objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagmega.compiler.core.passes.core.worker_count import default_search_workers
from flagmega.compiler.core.passes.distributed.search.reshard_sites import function_boundary_id, function_output_type
from flagmega.errors import IRVerificationError

if TYPE_CHECKING:
    from flagmega.compiler.core.passes.distributed.search.problem import SearchGraph


def _build_candidate_variables(graph, domains, bucket_map, model, cp_model):
    from flagmega.compiler.core.passes.distributed.search.solve import _candidate_distribution_complexity

    variables = {}
    for bucket in graph.buckets:
        node = graph.module.node_map[bucket.node_id]
        exact_inputs = {}
        if node.op == "builtin.get_item":
            for index in domains[bucket.node_id]:
                required = bucket.candidates[index].input_types
                exact_inputs.setdefault(required, []).append(index)
        for index in domains[bucket.node_id]:
            alias = None
            if node.op == "builtin.get_item" and len(exact_inputs[bucket.candidates[index].input_types]) == 1:
                required = bucket.candidates[index].input_types[0]
                source_id = node.inputs[0]
                matches = [i for i in domains[source_id] if bucket_map[source_id].candidates[i].return_type == required]
                if len(matches) == 1:
                    alias = variables.get((source_id, matches[0]))
            # A unique structural projection is determined by its producer.
            # Reuse that decision; implementation variants remain separate.
            variables[(bucket.node_id, index)] = (alias if alias is not None
                                                  else model.NewBoolVar(f"{bucket.node_id}__{index}"))
    for bucket in graph.buckets:
        model.AddExactlyOne([variables[(bucket.node_id, index)] for index in domains[bucket.node_id]])
    ordered_choices = (
        variables[(bucket.node_id, index)]
        for bucket in graph.buckets
        for index in sorted(domains[bucket.node_id], key=lambda i: (
            bucket.candidates[i].operation_cost,
            _candidate_distribution_complexity(bucket.candidates[i]), i,
        ))
    )
    model.AddDecisionStrategy(list(dict.fromkeys(ordered_choices)),
                              cp_model.CHOOSE_FIRST, cp_model.SELECT_MAX_VALUE)
    return variables


def _build_candidate_objective(graph, domains, variables, model):
    from flagmega.compiler.core.passes.distributed.search.solve import _candidate_distribution_complexity

    objective_terms = []
    objective_weights = []
    simplicity_weights = []
    # Constant islands are materialized into assets during compilation.
    runtime_invocations = {
        bucket.node_id: 0 if bucket.node_id in graph.constant_ids else graph.invocation_counts.get(bucket.node_id, 1)
        for bucket in graph.buckets
    }
    # Prefer a cheaper offline implementation within the same layout without
    # making offline work influence the runtime layout objective.
    offline_variants = {}
    for bucket in graph.buckets:
        if bucket.node_id not in graph.constant_ids:
            continue
        best_costs = {}
        higher_cost_indexes = set()
        for index in sorted(domains[bucket.node_id], key=lambda i: bucket.candidates[i].operation_cost):
            candidate = bucket.candidates[index]
            layout = (candidate.input_types, candidate.return_type)
            best_cost = best_costs.setdefault(layout, candidate.operation_cost)
            if candidate.operation_cost > best_cost:
                higher_cost_indexes.add(index)
        if higher_cost_indexes:
            offline_variants[bucket.node_id] = higher_cost_indexes
    offline_variant_buckets = len(offline_variants)
    simplicity_scale = offline_variant_buckets + 1
    fusion_variables = {}
    member_fusions = {}
    for ordinal, fusion in enumerate(graph.fusions):
        if any(member not in variables for member in fusion.members):
            continue
        active = model.NewBoolVar(f"fusion_{ordinal}")
        model.AddMinEquality(active, [variables[member] for member in fusion.members])
        fusion_variables[ordinal] = active
        for member in fusion.members:
            member_fusions.setdefault(member, []).append(active)
        objective_terms.append(active)
        objective_weights.append(fusion.operation_cost * fusion.invocation_count)
        simplicity_weights.append(0)
    for bucket in graph.buckets:
        for index, candidate in enumerate(bucket.candidates):
            if index not in domains[bucket.node_id]:
                continue
            member = (bucket.node_id, index)
            selected_var = variables[member]
            standalone = selected_var
            if member in member_fusions:
                standalone = model.NewBoolVar(f"standalone__{bucket.node_id}_{index}")
                # Every selected node is charged exactly once, either alone
                # or as part of the region the lowering rule will realize.
                model.Add(standalone + sum(member_fusions[member]) == selected_var)
                objective_terms.append(selected_var)
                objective_weights.append(0)
                simplicity_weights.append(simplicity_scale * _candidate_distribution_complexity(candidate))
            objective_terms.append(standalone)
            # Candidate construction rejects invalid ranges.  Do not clamp:
            # silently turning a broken negative/overflow estimate into a
            # legal objective would change compiler decisions.
            objective_weights.append(
                candidate.operation_cost
                * runtime_invocations[bucket.node_id]
            )
            simplicity_weights.append(
                0 if member in member_fusions else (
                    simplicity_scale * _candidate_distribution_complexity(candidate)
                    + int(index in offline_variants.get(bucket.node_id, ()))
                )
            )
    return (
        objective_terms,
        objective_weights,
        simplicity_weights,
        offline_variant_buckets,
        simplicity_scale,
        fusion_variables,
        runtime_invocations,
    )


def _add_operand_objective(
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
):
    for consumer in graph.module.nodes:
        consumer_bucket = bucket_map[consumer.id]
        for consumer_index, candidate in enumerate(consumer_bucket.candidates):
            if consumer_index not in domains[consumer.id]:
                continue
            consumer_var = variables[(consumer.id, consumer_index)]
            for input_index, producer_id in enumerate(consumer.inputs):
                required = candidate.input_types[input_index]
                type_matches = producers_by_return_type[producer_id].get(required, ())
                site_matches = reshard_producers.get(
                    (producer_id, consumer.id, consumer_index, input_index), ()
                )
                compatible = sorted(set(type_matches).union(site_matches)) if site_matches else list(type_matches)
                if not compatible:
                    model.Add(consumer_var == 0)
                    candidate_model.Add(consumer_var == 0)
                    continue
                if len(compatible) == len(domains[producer_id]):
                    # ExactlyOne(producer) makes this implication a tautology.
                    continue
                if len(compatible) == 1 and consumer_var is variables[(producer_id, compatible[0])]:
                    continue
                candidate_model.Add(
                    consumer_var
                    <= sum(variables[(producer_id, producer_index)] for producer_index in compatible)
                )
                if (producer_id, consumer.id, input_index) not in plan_variables:
                    # Positive-cost relation tables already own this legality.
                    model.Add(consumer_var <= sum(variables[(producer_id, i)] for i in compatible))

    for ordinal, ((_, invocations, cost), uses) in enumerate(publications.items()):
        published = model.NewBoolVar(f"publication_{ordinal}")
        model.AddMaxEquality(published, uses)
        objective_terms.append(published)
        objective_weights.append(cost * invocations)
        simplicity_weights.append(0)


def _add_abi_solver_constraints(model, candidate_model, graph, domains, variables, site_map, bucket_map):
    from flagmega.compiler.core.passes.distributed.search.loops import add_solver_constraints
    from flagmega.ir.core.region import is_region
    add_solver_constraints(model, candidate_model, graph, domains, variables, site_map)
    from flagmega.compiler.core.passes.distributed.materialize.call_boundaries import add_call_solver_constraints
    add_call_solver_constraints(model, candidate_model, graph, domains, variables, site_map)

    for function in graph.module.functions:
        if is_region(function) or function.name in graph.sharded_callees:
            continue
        consumer_id = function_boundary_id(function.name)
        for output_index, output_id in enumerate(function.outputs):
            target = function_output_type(
                graph.module, function.name, output_id, graph.placement)
            bucket = bucket_map[output_id]
            for producer_index, candidate in enumerate(bucket.candidates):
                if producer_index not in domains[output_id]:
                    continue
                if candidate.return_type == target:
                    continue
                if (output_id, producer_index, consumer_id, None, output_index) not in site_map:
                    model.Add(variables[(output_id, producer_index)] == 0)


def _bind_solver_objective(
    objective_weights,
    simplicity_weights,
    primary_scale,
    objective_terms,
    objective_coefficients,
    model,
    graph,
    candidate_model,
):
    maximum_objective = 0
    for index, (primary, simplicity) in enumerate(zip(
        objective_weights, simplicity_weights, strict=True
    )):
        coefficient = primary_scale * primary + simplicity
        _require_cp_sat_int64(
            coefficient, f"objective coefficient {index}"
        )
        maximum_objective += coefficient * objective_terms[index].Proto().domain[-1]
        _require_cp_sat_int64(
            maximum_objective, "maximum aggregate objective"
        )
        objective_coefficients.append(coefficient)
    model.Minimize(sum(
        coefficient * variable
        for coefficient, variable in zip(
            objective_coefficients, objective_terms, strict=True
        )
    ))
    validation = model.Validate()
    if validation:
        raise IRVerificationError(f"AutoDistributed CP-SAT model is invalid: {validation}", stage=graph.module.stage)
    model._flagmega_candidate_model = candidate_model


def _solve_distribution_model(cp_model, model, graph: SearchGraph):
    """Extract a distribution plan, or explain why no plan exists.

    The budget is spent on deterministic work rather than wall-clock seconds.
    A wall-clock deadline makes the extraction depend on how busy the machine
    is: the same model that closes on an idle host reaches only presolve on a
    loaded one, and CP-SAT then reports ``UNKNOWN`` with an empty solution
    pool.  ``UNKNOWN`` says nothing about the module -- infeasible candidate
    relations are already reported as ``INFEASIBLE`` by ``propagate_domains``
    -- so treating it as a compile failure turns machine load into a compiler
    error.

    Feasibility and optimality are therefore budgeted separately.  A first
    pass stops at the first feasible assignment, which is cheap because it
    ignores the objective entirely; that assignment is the fallback, so the
    pass can always produce a plan.  A second pass optimises from there and
    keeps whichever solution it improves to.  Only genuine infeasibility,
    where even the first pass finds no assignment, remains an error.
    """

    from flagmega.compiler.core.passes.distributed.search.solve import _positive_env_float, _positive_env_int

    workers = _positive_env_int(
        "FLAGMEGA_AD_SOLVE_WORKERS", default_search_workers())
    # Measured on the 45-layer GLM-5.3 graph: budgets of 30 and 120 reach the
    # identical objective (1447678284), while 600 spends 609s instead of 250s
    # for no improvement.  The objective search plateaus early on this model
    # class, so the larger default only bought compile time.  Raise
    # FLAGMEGA_AD_SOLVE_DETERMINISTIC_TIME for a graph that is still improving.
    budget = _positive_env_float("FLAGMEGA_AD_SOLVE_DETERMINISTIC_TIME", 30.0)

    def configure(solver):
        # Deterministic time is reproducible across runs and across machine
        # load; interleaved search keeps it reproducible with many workers.
        solver.parameters.max_deterministic_time = budget
        solver.parameters.num_workers = workers
        solver.parameters.interleave_search = True
        return solver

    # Dropping the objective is what makes the first pass cheap: the 45-layer
    # GLM-5.3-Flash model needs 0.9 deterministic units to prove feasibility
    # and more than 1400 to make progress on its 46-bit objective.
    relaxed = cp_model.CpModel()
    relaxed.Proto().CopyFrom(model.Proto())
    relaxed.Proto().ClearField("objective")
    candidate_model = getattr(model, "_flagmega_candidate_model", None)
    if candidate_model is not None:
        candidate_solver = configure(cp_model.CpSolver())
        candidate_solver.parameters.num_workers = 1
        candidate_solver.parameters.search_branching = cp_model.FIXED_SEARCH
        candidate_solver.parameters.stop_after_first_solution = True
        candidate_status = candidate_solver.Solve(candidate_model)
        if candidate_status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
            raise IRVerificationError(
                f"AutoDistributed CP-SAT extraction failed: {candidate_solver.StatusName(candidate_status)}",
                stage=graph.module.stage,
            )
        # Every supported pair has a legal path. Fix the proven candidate
        # assignment and complete its auxiliary variables in the full model;
        # this remains a full-model feasibility proof, including any extra
        # constraints supplied by a caller, rather than a candidate-only plan.
        candidate_solution = candidate_solver.ResponseProto().solution
        relaxed.Proto().solution_hint.Clear()
        relaxed.Proto().solution_hint.vars.extend(range(len(candidate_solution)))
        relaxed.Proto().solution_hint.values.extend(candidate_solution)
    feasibility = configure(cp_model.CpSolver())
    # Relation path/cost variables are consequences of the semantic choices.
    # The satisfaction search must choose those contracts first; a parallel
    # portfolio branching on auxiliary encodings can spend its entire budget
    # without completing one assignment. Optimality retains the full portfolio.
    feasibility.parameters.search_branching = cp_model.FIXED_SEARCH
    feasibility.parameters.num_workers = 1
    if candidate_model is not None:
        feasibility.parameters.fix_variables_to_their_hinted_value = True
    feasibility.parameters.stop_after_first_solution = True
    feasible_status = feasibility.Solve(relaxed)
    if feasible_status not in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
        raise IRVerificationError(
            "AutoDistributed CP-SAT extraction failed: "
            f"{feasibility.StatusName(feasible_status)}",
            stage=graph.module.stage,
        )

    optimizer = configure(cp_model.CpSolver())
    # Start the optimiser from the assignment feasibility already proved, so
    # the objective search improves a plan instead of searching for its first.
    hint = model.Proto().solution_hint
    hint.Clear()
    solution = feasibility.ResponseProto().solution
    hint.vars.extend(range(len(solution)))
    hint.values.extend(solution)
    status_value = optimizer.Solve(model)
    if status_value in {cp_model.OPTIMAL, cp_model.FEASIBLE}:
        return optimizer, status_value
    # The fallback plan is feasible but unoptimised; never report it as
    # optimal, because the relaxation it came from had no objective.
    return feasibility, cp_model.FEASIBLE


def _require_cp_sat_int64(value: int, description: str) -> None:
    """Reject an objective that OR-Tools cannot represent exactly."""

    maximum = (1 << 63) - 1
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        raise IRVerificationError(
            f"AutoDistributed {description} exceeds the signed 64-bit CP-SAT "
            f"range: {value}.",
        )
