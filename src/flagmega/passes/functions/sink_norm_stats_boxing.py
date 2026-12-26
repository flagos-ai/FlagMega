# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sink materializing NormStats boxings into reusable functions.

This is the flat-SSA counterpart of nncase's
``SinkNormStatsBoxingAcrossFunctionBoundariesPass``.  AutoDistribution has
already chosen exact distributed types.  The pass relocates only a proven
P(Sum)-to-B statistics boxing, preserving graph semantics while exposing the
collective and ``NormApply`` to the same later TIR fusion boundary.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.ir import Function, IRModule, Node, verify_module
from flagmega.passes.functions.norm_stats_boundary.graph import _call_sites, _node_owners, _user_map, _users_from_nodes
from flagmega.passes.functions.norm_stats_boundary.plan import _plan_norm_stats_call_variants
from flagmega.passes.functions.norm_stats_boundary.rewrite import (
    _clone_variant,
    _fresh_id,
    _fresh_point_id,
    _rewrite_norm_stats_calls,
)

if TYPE_CHECKING:
    from flagmega.passes.functions.norm_stats_boundary.plan import _CallPlan, _Variant


def sink_norm_stats_boxing_across_function_boundaries(module: IRModule) -> IRModule:
    """Move selected additive-statistics collectives across internal calls."""

    verify_module(module)
    owners = _node_owners(module)
    users = _user_map(module)
    calls_by_callee = _call_sites(module)
    variants: list[_Variant] = []
    call_plans: dict[str, _CallPlan] = {}

    _plan_norm_stats_call_variants(module, calls_by_callee, users, variants, call_plans)

    if not variants:
        return module

    primary_by_function = {
        variant.source.name: variant
        for variant in variants
        if variant.primary
    }
    occupied = {node.id for node in module.nodes}
    inserted_boxings: dict[tuple[str, int], Node] = {}
    for function_name, variant in primary_by_function.items():
        for index, plan in variant.parameters.items():
            parameter_id = variant.source.parameters[index]
            boxing_id = _fresh_id(f"{parameter_id}.materialized", occupied)
            occupied.add(boxing_id)
            inserted_boxings[(function_name, index)] = Node(
                boxing_id,
                "distributed.boxing",
                (parameter_id,),
                plan.materialized_type,
                attrs={"new_type": plan.materialized_type},
                metadata={
                    "introduced_by": "SinkNormStatsBoxingAcrossFunctionBoundaries",
                    "source_type": plan.partial_type,
                    "function": function_name,
                },
            )

    original_nodes: list[Node] = []
    removable_arguments: set[str] = set()
    _rewrite_norm_stats_calls(
        module, owners, primary_by_function, inserted_boxings, call_plans, occupied, original_nodes, removable_arguments
    )

    extra_variants = tuple(variant for variant in variants if not variant.primary)
    clone_maps: dict[str, dict[str, str]] = {}
    cloned_nodes: list[Node] = []
    cloned_functions: list[Function] = []
    for variant in extra_variants:
        clone_map, nodes, function = _clone_variant(
            module,
            variant,
            owners,
            call_plans,
            occupied,
        )
        clone_maps[variant.name] = clone_map
        cloned_nodes.extend(nodes)
        cloned_functions.append(function)

    functions: list[Function] = []
    for function in module.functions:
        primary = primary_by_function.get(function.name)
        functions.append(
            replace(
                function,
                attrs={
                    **dict(function.attrs),
                    "norm_stats_boundary_specialization": tuple(
                        sorted(primary.parameters)
                    ),
                },
            )
            if primary is not None else function
        )
        functions.extend(
            variant_function
            for variant_function in cloned_functions
            if next(
                value.source.name
                for value in extra_variants
                if value.name == variant_function.name
            ) == function.name
        )

    points = list(module.selection_points)
    selections = list(module.selections)
    selection_map = {record.point_id: record for record in module.selections}
    for variant in extra_variants:
        clone_map = clone_maps[variant.name]
        for point in module.selection_points:
            if point.owner not in clone_map:
                continue
            point_id = _fresh_point_id(f"{point.id}.{variant.name}", {value.id for value in points})
            points.append(replace(point, id=point_id, owner=clone_map[point.owner]))
            record = selection_map.get(point.id)
            if record is not None:
                selections.append(replace(record, point_id=point_id))

    # Replaced call arguments are compiler-created roots.  Drop them only when
    # the transformed graph has no remaining use; unrelated dead/editable IR is
    # deliberately preserved.
    all_nodes = original_nodes + cloned_nodes
    remaining_users = _users_from_nodes(all_nodes)
    removed = {
        node_id for node_id in removable_arguments
        if not remaining_users.get(node_id)
        and all(node_id not in (*fn.parameters, *fn.outputs) for fn in functions)
    }
    if removed:
        all_nodes = [node for node in all_nodes if node.id not in removed]
        points = [point for point in points if point.owner not in removed]
        live_points = {point.id for point in points}
        selections = [record for record in selections if record.point_id in live_points]

    result = replace(
        module,
        nodes=tuple(all_nodes),
        functions=tuple(functions),
        selection_points=tuple(points),
        selections=tuple(selections),
    )
    return verify_module(result)


__all__ = ["sink_norm_stats_boxing_across_function_boundaries"]
