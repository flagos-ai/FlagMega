# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonicalize selected packed, planar, and routed weight layouts."""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node, TensorType
from flagmega.ir.tir.kernels.kernel_definition import replace_kernel_callables
from flagmega.passes.core.constants import ConstantPhase, constant_phase, freeze_constant_islands, thaw_constant_islands
from flagmega.passes.tir.lowering.weights.planar_q4 import (
    canonicalize_planar_q4_weights,
    is_planar_q4_weight_candidate,
)
from flagmega.passes.tir.lowering.weights.qkv_abi import _rewrite_call_inputs, _rewrite_graph_function, _rewrite_kernel
from flagmega.passes.tir.lowering.weights.qkv_discovery import (
    _discover_function_plans,
    _discover_kernel_plans,
    _verify_no_independent_parameter_uses,
)
from flagmega.passes.tir.lowering.weights.qkv_layout import PackedQKVParallelLinear as PackedQKVParallelLinear
from flagmega.passes.tir.lowering.weights.qkv_layout import RMSPackedQKVParallelLinear as RMSPackedQKVParallelLinear
from flagmega.passes.tir.lowering.weights.qkv_layout import fused_weight_n_shares as fused_weight_n_shares
from flagmega.passes.tir.lowering.weights.routed_q4 import canonicalize_planar_routed_q4_weights


def canonicalize_packed_qkv_weights(module: IRModule) -> IRModule:
    """Rewrite selected packed-QKV calls and propagate their fused RHS ABI.

    Frozen recipe graphs are thawed structurally, extended with the fused
    owner-local materialization, and immediately frozen again. Removed
    optimization decisions are never reconstructed or re-run.
    """

    kernel_plans = _discover_kernel_plans(module)
    if not kernel_plans:
        return module
    refreeze = constant_phase(module) is ConstantPhase.FROZEN
    if refreeze:
        module = thaw_constant_islands(module)
    function_plans, call_owners = _discover_function_plans(module, kernel_plans)
    entry_plan = function_plans[module.entry]
    if entry_plan.parameter_groups:
        raise IRVerificationError(
            "Entry ABI cannot expose unfused packed Q/K/V weight parameters; "
            "they must resolve to compiler-owned constants before TIR selection.",
            stage=module.stage,
        )
    _verify_no_independent_parameter_uses(module, function_plans)

    prim_functions = tuple(
        _rewrite_kernel(function, kernel_plans[function.name])
        if function.name in kernel_plans else function
        for function in module.kernel_callable_map.values()
    )
    removed_parameters = {
        module.functions[index].parameters[parameter_index]
        for index, function in enumerate(module.functions)
        for parameter_index in (
            value
            for group in function_plans[function.name].parameter_groups.values()
            for value in group.indices
        )
    }
    removed_parameter_adapters = {
        adapter
        for plan in function_plans.values()
        for adapter in plan.parameter_adapters
    }
    inserted_parameters = {
        group.fused_parameter.id: group.fused_parameter
        for plan in function_plans.values()
        for group in plan.parameter_groups.values()
    }
    insert_after = {
        plan.function.parameters[group.q_index]: group.fused_parameter
        for plan in function_plans.values()
        for group in plan.parameter_groups.values()
    }

    nodes: list[Node] = []
    fused_values: dict[tuple[str, tuple[str, str, str], TensorType], str] = {}
    for node in module.nodes:
        if node.id in removed_parameters:
            if node.id in insert_after:
                nodes.append(insert_after[node.id])
            continue
        if node.id in removed_parameter_adapters:
            continue
        owner = call_owners.get(node.id)
        if owner is None:
            nodes.append(node)
            continue
        plan = function_plans[owner]
        groups = plan.call_groups[node.id]
        rewritten_inputs, helpers = _rewrite_call_inputs(
            node,
            groups,
            plan,
            module,
            fused_values,
        )
        nodes.extend(helpers)
        nodes.append(replace(node, inputs=rewritten_inputs, metadata={
            **dict(node.metadata),
            "canonicalized_packed_qkv_rhs": True,
        }))

    functions = tuple(
        _rewrite_graph_function(function, function_plans[function.name])
        for function in module.functions
    )
    # Every synthesized parameter must have replaced exactly one original Q
    # parameter.  This catches stale plans before the ordinary verifier sees a
    # less useful missing-node error.
    materialized_ids = {node.id for node in nodes}
    missing = set(inserted_parameters) - materialized_ids
    if missing:  # pragma: no cover - guarded by deterministic insertion above.
        raise IRVerificationError(
            f"Packed-QKV fused parameters were not materialized: {sorted(missing)}.",
            stage=module.stage,
        )
    removed_point_ids = {
        point.id
        for point in module.selection_points
        if point.owner in removed_parameter_adapters
    }
    result = replace_kernel_callables(
        module,
        prim_functions,
        nodes=tuple(nodes),
        functions=functions,
        selection_points=tuple(
            point
            for point in module.selection_points
            if point.id not in removed_point_ids
        ),
        selections=tuple(
            selection
            for selection in module.selections
            if selection.point_id not in removed_point_ids
        ),
    )
    return freeze_constant_islands(result) if refreeze else result


def canonicalize_planar_weights(module: IRModule, *, include_routed: bool = True) -> IRModule:
    """Materialize readonly layouts declared by the selected kernel dispatches."""
    if include_routed:
        module = canonicalize_planar_routed_q4_weights(module)
    return canonicalize_planar_q4_weights(module)


@dataclass(frozen=True)
class CanonicalizePackedQKVWeightsPass:
    name: str = "CanonicalizePackedQKVWeights"
    preserves: frozenset[str] = frozenset()

    def run(self, module: IRModule) -> IRModule:
        return canonicalize_packed_qkv_weights(module)


__all__ = [
    "CanonicalizePackedQKVWeightsPass",
    "canonicalize_packed_qkv_weights",
    "canonicalize_planar_weights",
    "is_planar_q4_weight_candidate",
]
