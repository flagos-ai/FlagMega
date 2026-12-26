# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.ir import DistributedType, Function, Node, ReduceOp, SBPBroadCast, SBPPartial
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.ops.nn.norm.norm_stats import NormStats
from flagmega.passes.functions.norm_stats_boundary.rewrite import _instantiated_local_type


@dataclass(frozen=True)
class _Consumer:
    binding_id: str | None
    source_parameter_index: int | None
    local_input_id: str
    axis: int
    use_mean: bool


@dataclass(frozen=True)
class _ParameterPlan:
    partial_type: DistributedType
    materialized_type: DistributedType


@dataclass(frozen=True)
class _ArgumentPlan:
    kind: str
    value_id: str
    partial_type: DistributedType
    consumer: _Consumer


@dataclass(frozen=True)
class _CallPlan:
    callee: str
    arguments: Mapping[int, _ArgumentPlan]


@dataclass(frozen=True)
class _Variant:
    source: Function
    name: str
    parameters: Mapping[int, _ParameterPlan]
    calls: tuple[str, ...]
    primary: bool


def _plan_norm_stats_call_variants(module, calls_by_callee, users, variants, call_plans):
    for function in module.functions:
        if function.name == module.entry:
            continue
        calls = calls_by_callee.get(function.name, ())
        if not calls:
            continue
        candidates = _parameter_candidates(module, function, users)
        if not candidates:
            continue

        grouped: dict[
            tuple[tuple[int, DistributedType, DistributedType], ...],
            list[tuple[Node, dict[int, _ArgumentPlan]]],
        ] = {}
        for call in calls:
            parameters: dict[int, _ParameterPlan] = {}
            arguments: dict[int, _ArgumentPlan] = {}
            for index, (materialized_type, consumer) in candidates.items():
                argument = _partial_call_argument(
                    module,
                    call,
                    index,
                    materialized_type,
                    consumer,
                )
                if argument is None:
                    continue
                parameters[index] = _ParameterPlan(
                    argument.partial_type,
                    materialized_type,
                )
                arguments[index] = argument
            if not parameters:
                continue
            key = tuple(
                (index, plan.partial_type, plan.materialized_type)
                for index, plan in sorted(parameters.items())
            )
            grouped.setdefault(key, []).append((call, arguments))

        if not grouped:
            continue
        planned_count = sum(len(values) for values in grouped.values())
        keep_unspecialized_primary = planned_count != len(calls)
        suffix = 1
        for group_index, (key, planned) in enumerate(grouped.items()):
            primary = not keep_unspecialized_primary and group_index == 0
            name = function.name if primary else (
                f"{function.name}_norm_stats_layout_{suffix}"
            )
            if not primary:
                suffix += 1
            parameter_plans = {
                index: _ParameterPlan(partial, materialized)
                for index, partial, materialized in key
            }
            variant = _Variant(
                function,
                name,
                parameter_plans,
                tuple(call.id for call, _ in planned),
                primary,
            )
            variants.append(variant)
            for call, arguments in planned:
                call_plans[call.id] = _CallPlan(name, arguments)


def _parameter_candidates(module, function, users):
    node_map = module.node_map
    body = {node.id for node in function_nodes(module, function)}
    result: dict[int, tuple[DistributedType, _Consumer]] = {}
    for index, parameter_id in enumerate(function.parameters):
        parameter = node_map[parameter_id]
        # Function results are semantic uses even though flat SSA represents
        # them on Function.outputs rather than as an explicit tuple node.
        if parameter_id in function.outputs:
            continue
        if not isinstance(parameter.type, DistributedType):
            continue
        materialized = parameter.type
        if materialized.partial is not None:
            continue
        body_users = tuple(node for node in users.get(parameter_id, ()) if node.id in body)
        if len(body_users) != 1 or body_users[0].inputs.count(parameter_id) != 1:
            continue
        first = body_users[0]
        if first.op == "nn.norm_apply" and first.inputs[1] == parameter_id:
            result[index] = (materialized, _Consumer(
                None,
                None,
                first.inputs[0],
                int(first.attrs["axis"]),
                bool(first.attrs["use_mean"]),
            ))
            continue
        if (
            first.op != "nn.bind_norm_stats"
            or first.inputs[1] != parameter_id
            or first.inputs[0] not in function.parameters
        ):
            continue
        binding_users = tuple(node for node in users.get(first.id, ()) if node.id in body)
        if (
            len(binding_users) != 1
            or binding_users[0].op != "nn.norm_apply"
            or binding_users[0].inputs[1] != first.id
            or binding_users[0].inputs.count(first.id) != 1
        ):
            continue
        apply = binding_users[0]
        if (
            int(first.attrs["axis"]) != int(apply.attrs["axis"])
            or bool(first.attrs["use_mean"]) != bool(apply.attrs["use_mean"])
        ):
            continue
        source_id = first.inputs[0]
        if not _is_sharded_view_of(module, apply.inputs[0], source_id):
            continue
        result[index] = (materialized, _Consumer(
            first.id,
            function.parameters.index(source_id),
            apply.inputs[0],
            int(first.attrs["axis"]),
            bool(first.attrs["use_mean"]),
        ))
    return result


def _partial_call_argument(
    module,
    call,
    parameter_index,
    materialized_type,
    consumer,
):
    argument = module.node_map[call.inputs[parameter_index]]
    if (
        argument.op == "distributed.boxing"
        and argument.type == materialized_type
        and argument.attrs["new_type"] == materialized_type
    ):
        source = module.node_map[argument.inputs[0]]
        if _is_supported_partial_type(source.type, materialized_type):
            return _ArgumentPlan("existing_partial", source.id, source.type, consumer)

    if (
        consumer.binding_id is None
        or consumer.source_parameter_index is None
        or argument.op != "nn.norm_stats"
        or argument.attrs.get("compute_profile", "default") != "default"
        or argument.type != materialized_type
        or int(argument.attrs["axis"]) != consumer.axis
        or bool(argument.attrs["use_mean"]) != consumer.use_mean
        or argument.inputs[0] != call.inputs[consumer.source_parameter_index]
    ):
        return None
    local_type = _instantiated_local_type(module, consumer.local_input_id)
    local_node = Node("<local-input>", "builtin.var", (), local_type, attrs={"name": "local"})
    partial_type = NormStats.infer_type(
        (local_node,),
        {"axis": consumer.axis, "use_mean": consumer.use_mean},
    )
    if not _is_supported_partial_type(partial_type, materialized_type):
        return None
    return _ArgumentPlan("local_seed", argument.id, partial_type, consumer)


def _is_sharded_view_of(module, value_id, source_id):
    current = value_id
    while current != source_id:
        node = module.node_map[current]
        if node.op != "distributed.sharded_view" or len(node.inputs) != 1:
            return False
        current = node.inputs[0]
    return True


def _is_supported_partial_type(partial, materialized):
    return (
        isinstance(partial, DistributedType)
        and isinstance(materialized, DistributedType)
        and isinstance(partial.partial, SBPPartial)
        and partial.partial.reduce_op is ReduceOp.SUM
        and all(0 <= axis < partial.placement.rank for axis in partial.partial.axes)
        and all(isinstance(policy, SBPBroadCast) for policy in partial.axis_policies)
        and materialized.partial is None
        and all(isinstance(policy, SBPBroadCast) for policy in materialized.axis_policies)
        and partial.tensor == materialized.tensor
        and partial.placement == materialized.placement
    )


def _parameter_index(function, node_id):
    try:
        return function.parameters.index(node_id)
    except ValueError:
        return -1
