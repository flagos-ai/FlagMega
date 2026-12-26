# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite."""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import Function, Node
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.passes.functions.norm_stats_boundary.graph import _single_owner


def _rewrite_norm_stats_calls(
    module, owners, primary_by_function, inserted_boxings, call_plans, occupied, original_nodes, removable_arguments
):
    from flagmega.passes.functions.norm_stats_boundary.plan import _parameter_index

    for node in module.nodes:
        owner = _single_owner(owners, node.id)
        primary = primary_by_function.get(owner) if owner is not None else None
        rewritten = node
        if primary is not None:
            parameter_index = _parameter_index(primary.source, node.id)
            if parameter_index in primary.parameters:
                rewritten = replace(
                    rewritten,
                    type=primary.parameters[parameter_index].partial_type,
                    metadata={
                        **dict(rewritten.metadata),
                        "norm_stats_boundary": "partial",
                    },
                )
            substitutions = {
                primary.source.parameters[index]: inserted_boxings[(owner, index)].id
                for index in primary.parameters
            }
            rewritten = replace(
                rewritten,
                inputs=tuple(substitutions.get(value, value) for value in rewritten.inputs),
            )

        call_plan = call_plans.get(node.id)
        if call_plan is not None:
            rewritten, helpers, removed = _rewrite_call(
                node,
                rewritten,
                call_plan,
                module,
                occupied,
                input_map={
                    original: replacement
                    for original, replacement in (
                        zip(node.inputs, rewritten.inputs, strict=True)
                    )
                },
            )
            original_nodes.extend(helpers)
            removable_arguments.update(removed)
        original_nodes.append(rewritten)

        if primary is not None:
            parameter_index = _parameter_index(primary.source, node.id)
            boxing = inserted_boxings.get((owner, parameter_index))
            if boxing is not None:
                original_nodes.append(boxing)


def _rewrite_call(original, rewritten, plan, module, occupied, *, input_map):
    inputs = list(rewritten.inputs)
    helpers: list[Node] = []
    removed: set[str] = set()
    for index, argument in plan.arguments.items():
        old_root = original.inputs[index]
        removed.add(old_root)
        if argument.kind == "existing_partial":
            inputs[index] = input_map.get(argument.value_id, argument.value_id)
            continue
        source_index = argument.consumer.source_parameter_index
        assert source_index is not None
        source_id = inputs[source_index]
        local_id = _clone_sharded_view_chain(
            module,
            argument.consumer.local_input_id,
            module.function_map[str(original.attrs["callee"])].parameters[source_index],
            source_id,
            f"{original.id}.norm_stats_seed",
            occupied,
            helpers,
            input_map=input_map,
        )
        stats_id = _fresh_id(f"{original.id}.partial_norm_stats", occupied)
        occupied.add(stats_id)
        helpers.append(Node(
            stats_id,
            "nn.norm_stats",
            (local_id,),
            argument.partial_type,
            attrs={"axis": argument.consumer.axis, "use_mean": argument.consumer.use_mean},
            metadata={
                "introduced_by": "SinkNormStatsBoxingAcrossFunctionBoundaries",
                "role": "partial_seed",
            },
        ))
        inputs[index] = stats_id
    return replace(
        rewritten,
        inputs=tuple(inputs),
        attrs={**dict(rewritten.attrs), "callee": plan.callee},
        metadata={
            **dict(rewritten.metadata),
            "norm_stats_boundary": "partial",
        },
    ), helpers, removed


def _clone_variant(module, variant, owners, call_plans, occupied):
    from flagmega.passes.functions.norm_stats_boundary.plan import _parameter_index

    source_nodes = function_nodes(module, variant.source)
    private = {
        node.id for node in source_nodes
        if owners.get(node.id) == {variant.source.name}
        and (
            node.id in variant.source.parameters
            or node.inputs
            or node.op == "builtin.var"
        )
    }
    mapping: dict[str, str] = {}
    result: list[Node] = []
    materialized_by_parameter: dict[str, str] = {}
    suffix = variant.name
    for node in source_nodes:
        if node.id not in private:
            continue
        clone_id = _fresh_id(f"{node.id}.{suffix}", occupied)
        occupied.add(clone_id)
        mapping[node.id] = clone_id
        index = _parameter_index(variant.source, node.id)
        plan = variant.parameters.get(index)
        clone = replace(
            node,
            id=clone_id,
            inputs=tuple(mapping.get(value, value) for value in node.inputs),
            type=plan.partial_type if plan is not None else node.type,
            metadata={
                **dict(node.metadata),
                "cloned_for_function_variant": variant.name,
                **({"norm_stats_boundary": "partial"} if plan is not None else {}),
            },
        )
        if plan is not None:
            result.append(clone)
            boxing_id = _fresh_id(f"{clone_id}.materialized", occupied)
            occupied.add(boxing_id)
            boxing = Node(
                boxing_id,
                "distributed.boxing",
                (clone_id,),
                plan.materialized_type,
                attrs={"new_type": plan.materialized_type},
                metadata={
                    "introduced_by": "SinkNormStatsBoxingAcrossFunctionBoundaries",
                    "source_type": plan.partial_type,
                    "function": variant.name,
                },
            )
            result.append(boxing)
            materialized_by_parameter[node.id] = boxing_id
            continue

        substitutions = {
            parameter_id: materialized
            for parameter_id, materialized in materialized_by_parameter.items()
        }
        clone = replace(
            clone,
            inputs=tuple(substitutions.get(value, mapping.get(value, value)) for value in node.inputs),
        )
        call_plan = call_plans.get(node.id)
        if call_plan is not None:
            clone, helpers, _ = _rewrite_call(
                node,
                clone,
                call_plan,
                module,
                occupied,
                input_map={
                    value: substitutions.get(value, mapping.get(value, value))
                    for value in module.node_map
                },
            )
            result.extend(helpers)
        result.append(clone)

    parameters = tuple(mapping.get(value, value) for value in variant.source.parameters)
    outputs = tuple(mapping.get(value, value) for value in variant.source.outputs)
    function = Function(
        variant.name,
        parameters,
        outputs,
        {
            **dict(variant.source.attrs),
            "specialized_from": variant.source.name,
            "norm_stats_boundary_specialization": tuple(sorted(variant.parameters)),
        },
    )
    return mapping, result, function


def _clone_sharded_view_chain(
    module,
    value_id,
    source_parameter_id,
    replacement_id,
    prefix,
    occupied,
    output,
    *,
    input_map,
):
    if value_id == source_parameter_id:
        return replacement_id
    node = module.node_map[value_id]
    if node.op != "distributed.sharded_view" or len(node.inputs) != 1:
        raise ValueError(
            f"NormStats local input {value_id!r} is not a ShardedView chain."
        )
    parent = _clone_sharded_view_chain(
        module,
        node.inputs[0],
        source_parameter_id,
        replacement_id,
        prefix,
        occupied,
        output,
        input_map=input_map,
    )
    clone_id = _fresh_id(f"{prefix}.{node.id}", occupied)
    occupied.add(clone_id)
    output.append(replace(
        node,
        id=clone_id,
        inputs=(input_map.get(parent, parent),),
        metadata={
            **dict(node.metadata),
            "introduced_by": "SinkNormStatsBoxingAcrossFunctionBoundaries",
            "role": "partial_seed_view",
        },
    ))
    return clone_id


def _instantiated_local_type(module, value_id):
    node = module.node_map[value_id]
    if node.op == "distributed.sharded_view":
        return node.type
    return node.type


def _fresh_id(base, occupied):
    if base not in occupied:
        return base
    index = 1
    while f"{base}_{index}" in occupied:
        index += 1
    return f"{base}_{index}"


def _fresh_point_id(base, occupied):
    return _fresh_id(base, occupied)
