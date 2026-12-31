# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reshard sites."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardRealizationContext,
    DistributedReshardRealizationPolicy,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.compiler.core.passes.distributed.materialize.reshard import (
    DistributedReshardPlan,
    DistributedReshardPlanner,
)
from flagmega.compiler.core.passes.distributed.search.candidate_nodes import _interface_type, source_kind_for_node
from flagmega.compiler.core.passes.distributed.search.problem import ReshardSite
from flagmega.compiler.core.passes.functions import function_nodes
from flagmega.ir import IRModule, IRType, ParameterKind, Placement, TupleType, get_definition

if TYPE_CHECKING:
    from flagmega.compiler.core.passes.distributed.search.problem import SearchGraph


def _collect_operand_reshard_sites(
    module, bucket_map, domains, reshard_plans, realization_policy, sites, node_invocations
):
    for consumer in module.nodes:
        if consumer.op == "builtin.get_item":
            # Tuple projection is structural: adapting the whole tuple here
            # also converts unread fields. Forward closure provides each
            # actual producer tuple; any needed conversion belongs on the
            # projected field's consumer edge, including Partial reduction.
            continue
        consumer_bucket = bucket_map[consumer.id]
        for consumer_index, candidate in enumerate(consumer_bucket.candidates):
            if consumer_index not in domains[consumer.id]:
                continue
            for input_index, producer_id in enumerate(consumer.inputs):
                target_type = candidate.input_types[input_index]
                for producer_index, producer in enumerate(bucket_map[producer_id].candidates):
                    if producer_index not in domains[producer_id]:
                        continue
                    # Native structural candidates encode one exact Cartesian
                    # product of their producer choices and must not be
                    # weakened by an unrelated adapter edge.  Only the
                    # demand-closure candidates above intentionally admit
                    # field-wise adaptation.
                    if (
                        consumer.op == "builtin.tuple"
                        and "provider-demanded-tuple-layout"
                        not in candidate.objective_evidence
                    ):
                        continue
                    plans = reshard_plans(
                        producer.return_type,
                        target_type,
                        realization_policy,
                        source_kind_for_node(module.node_map[producer_id]),
                        DistributedReshardUsageKind.INTERNAL,
                    )
                    if plans:
                        sites.append(ReshardSite(
                            producer_id,
                            producer_index,
                            consumer.id,
                            consumer_index,
                            input_index,
                            target_type,
                            plans,
                            DistributedReshardUsageKind.INTERNAL.value,
                            node_invocations.get(consumer.id, 1),
                        ))


def _collect_boundary_reshard_sites(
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
):
    from flagmega.compiler.core.passes.distributed.search.loops import loop_edges
    for parameter, output, yield_index in loop_edges(module):
        for consumer_index, candidate in enumerate(bucket_map[parameter].candidates):
            if consumer_index not in domains[parameter]:
                continue
            for producer_index, producer in enumerate(bucket_map[output].candidates):
                if producer_index not in domains[output]:
                    continue
                plans = reshard_plans(
                    producer.return_type, candidate.return_type, realization_policy,
                    source_kind_for_node(module.node_map[output]),
                    DistributedReshardUsageKind.FUNCTION_BOUNDARY,
                )
                if plans:
                    sites.append(ReshardSite(
                        output, producer_index, parameter, consumer_index, yield_index,
                        candidate.return_type, plans, DistributedReshardUsageKind.FUNCTION_BOUNDARY.value,
                        node_invocations.get(output, 1), edge_kind="loop_yield",
                    ))
    for output_id, call_id, output_index in call_output_edges(module, sharded_callees):
        call = module.node_map[call_id]
        usage = DistributedReshardUsageKind.FUNCTION_BOUNDARY
        for abi_index in sorted(domains[call_id]):
            abi = bucket_map[call_id].candidates[abi_index]
            target_type = call_output_type(module, call_id, abi, output_index)
            for producer_index in sorted(domains[output_id]):
                producer = bucket_map[output_id].candidates[producer_index]
                plans = reshard_plans(
                    producer.return_type, target_type, realization_policy,
                    source_kind_for_node(module.node_map[output_id]), usage,
                )
                if plans:
                    sites.append(ReshardSite(
                        output_id, producer_index, call_id, abi_index, output_index, target_type, plans,
                        usage.value, function_invocations.get(str(call.attrs["callee"]), 1), edge_kind="call_output",
                    ))
    for function in module.functions:
        if is_region(function) or function.name in sharded_callees:
            continue
        consumer_id = function_boundary_id(function.name)
        for output_index, output_id in enumerate(function.outputs):
            target_type = function_output_type(module, function.name, output_id, placement)
            for producer_index, producer in enumerate(bucket_map[output_id].candidates):
                if producer_index not in domains[output_id]:
                    continue
                usage = (
                    DistributedReshardUsageKind.PROGRAM_OUTPUT
                    if function.name == module.entry
                    else DistributedReshardUsageKind.FUNCTION_BOUNDARY
                )
                plans = reshard_plans(
                    producer.return_type,
                    target_type,
                    realization_policy,
                    source_kind_for_node(module.node_map[output_id]),
                    usage,
                )
                if plans:
                    sites.append(ReshardSite(
                        output_id,
                        producer_index,
                        consumer_id,
                        None,
                        output_index,
                        target_type,
                        plans,
                        usage.value,
                        function_invocations.get(function.name, 1),
                    ))


def _infer_function_parameter_kinds(
    module: IRModule,
) -> dict[str, tuple[ParameterKind, ...]]:
    """Infer nncase ParameterKind at reusable-function boundaries.

    A graph function has no separate signature object for semantic operand
    kinds.  Derive it from every direct use of each formal.  Attribute-only
    formals (dimensions, state handles, launch controls) stay ordinary values;
    any data/structural use makes the formal an Input.  Recursive calls are
    handled callee-first and cycles conservatively become Inputs.
    """

    users: dict[str, list[tuple[object, int]]] = {}
    for function in module.functions:
        for node in function_nodes(module, function):
            for index, input_id in enumerate(node.inputs):
                users.setdefault(input_id, []).append((node, index))

    memo: dict[str, tuple[ParameterKind, ...]] = {}
    active: set[str] = set()

    def classify_function(name: str) -> tuple[ParameterKind, ...]:
        if name in memo:
            return memo[name]
        function = module.function_map[name]
        if name in active:
            return tuple(ParameterKind.INPUT for _ in function.parameters)
        active.add(name)
        result: list[ParameterKind] = []
        for parameter_id in function.parameters:
            kinds: list[ParameterKind] = []
            for user, input_index in users.get(parameter_id, ()):
                if user.op == "builtin.call":
                    callee_name = str(user.attrs["callee"])
                    callee_kinds = classify_function(callee_name)
                    kinds.append(callee_kinds[input_index])
                    continue
                try:
                    definition = get_definition(user.op)
                except KeyError:
                    kinds.append(ParameterKind.INPUT)
                    continue
                if input_index >= len(definition.input_parameters):
                    kinds.append(ParameterKind.INPUT)
                    continue
                kinds.append(
                    definition.input_parameters[input_index].parameter_kind
                )
            result.append(
                ParameterKind.ATTRIBUTE
                if kinds and all(kind == ParameterKind.ATTRIBUTE for kind in kinds)
                else ParameterKind.INPUT
            )
        active.remove(name)
        memo[name] = tuple(result)
        return memo[name]

    for function in module.functions:
        classify_function(function.name)
    return memo


def _reshard_plans(
    source: IRType,
    target: IRType,
    policy: DistributedReshardRealizationPolicy,
    source_kind: DistributedReshardSourceKind,
    usage_kind: DistributedReshardUsageKind,
) -> tuple[DistributedReshardPlan, ...]:
    if source == target:
        return ()
    if isinstance(source, TupleType) or isinstance(target, TupleType):
        return ()
    def can_realize(edge_source: IRType, edge_target: IRType) -> bool:
        edge_source_kind = source_kind if edge_source == source else DistributedReshardSourceKind.INTERNAL
        edge_usage_kind = usage_kind if edge_target == target else DistributedReshardUsageKind.INTERNAL
        return policy.classify(DistributedReshardRealizationContext(
            edge_source,
            edge_target,
            edge_source_kind,
            edge_usage_kind,
        )) != DistributedReshardRealization.UNSUPPORTED

    return DistributedReshardPlanner.plan(source, target, can_realize)


def _realized_reshard_plan_cost(
    graph: SearchGraph,
    site: ReshardSite,
    source_type: IRType,
    plan: DistributedReshardPlan,
) -> int:
    """Cost the physical realization selected for every reshard edge.

    A semantic type transition is not necessarily a byte transfer. A local
    ``ShardedView`` is free, while a widening internal view pays the target's
    grid-publication cost; ``Boxing`` pays the regular transfer estimate.
    """

    total = 0
    previous = source_type
    source_kind = (
        DistributedReshardSourceKind.CONSTANT
        if site.producer_id in graph.constant_ids
        else source_kind_for_node(graph.module.node_map[site.producer_id])
    )
    usage = DistributedReshardUsageKind(site.usage)
    key = (source_type, plan, source_kind, usage)
    if key in graph._realized_costs:
        return graph._realized_costs[key]
    for index, step in enumerate(plan.step_types):
        realization = graph.realization_analysis.classify(
            DistributedReshardRealizationContext(
                previous,
                step,
                source_kind if index == 0 else DistributedReshardSourceKind.INTERNAL,
                usage if index + 1 == len(plan.step_types)
                else DistributedReshardUsageKind.INTERNAL,
            )
        )
        total = min(
            total + graph.reshard_cost_model.realization_cost(
                DistributedReshardRealizationContext(
                    previous,
                    step,
                    source_kind
                    if index == 0
                    else DistributedReshardSourceKind.INTERNAL,
                    usage
                    if index + 1 == len(plan.step_types)
                    else DistributedReshardUsageKind.INTERNAL,
                ),
                realization,
            ),
            2_000_000_000,
        )
        previous = step
    graph._realized_costs[key] = total
    return total


def function_boundary_id(function_name: str) -> str:
    return f"@function:{function_name}"


def function_output_type(
    module: IRModule,
    function_name: str,
    output_id: str,
    placement: Placement,
) -> IRType:
    """Return the boundary type demanded after AutoDistributed.

    A call and its callee share declared distributed tensor interfaces.
    Unannotated logical tensor leaves keep the recursively broadcast default.
    The output demand must match the call candidate's physical ABI.
    """

    output_type = module.node_map[output_id].type
    return _interface_type(output_type, placement)
