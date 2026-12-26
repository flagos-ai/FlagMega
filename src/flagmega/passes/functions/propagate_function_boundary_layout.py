# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Plan and propagate tensor layouts across reusable function boundaries.

The pass follows nncase's module-level algorithm: collect an identity variant,
an internal canonical variant, and variants demanded by callers; select one
variant per reusable callee with CP-SAT; specialize each callee once; then
rewrite every call to the same ABI.  The transformation runs to a fixed point
so nested layout chains cross one boundary at a time.

Pack, Unpack, Permute (the generalized Transpose form), and Bitcast are the
representable tensor-layout transforms in this stage.  Distributed boundary
layouts remain in the post-AutoDistribution pass because their physical
realization requires target placement policy.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, verify_module
from flagmega.passes.functions.packed_boundary.calls import (
    _fresh_id,
    _plan_packed_boundary_views,
    _plan_packed_projections,
    _plan_source_packs,
    _resolve,
)
from flagmega.passes.functions.packed_boundary.discovery import _calls_by_callee, _collect_candidate_layouts, _user_map
from flagmega.passes.functions.packed_boundary.rewrite import (
    _rewrite_packed_boundary_nodes,
    _rewritten_functions,
)
from flagmega.passes.functions.packed_boundary.solve import _select_layouts

if TYPE_CHECKING:
    from flagmega.passes.functions.packed_boundary.types import _OutputLayout


_MAX_PLANNING_ITERATIONS = 8


def propagate_function_boundary_layouts(module: IRModule) -> IRModule:
    """Select and move Pack/Unpack contracts to internal function calls."""

    current = verify_module(module)
    for iteration in range(_MAX_PLANNING_ITERATIONS):
        rewritten = _propagate_one_iteration(
            current,
            enable_caller_output_demand=iteration == 0,
        )
        if rewritten is current:
            return current
        current = rewritten
    remaining = _collect_candidate_layouts(
        current, enable_caller_output_demand=False)
    if remaining:
        details = ", ".join(
            f"{name}: {[candidate.candidate_id for candidate in candidates]}"
            for name, candidates in sorted(remaining.items())
        )
        raise IRVerificationError(
            "Function boundary layout planning did not converge within "
            f"{_MAX_PLANNING_ITERATIONS} iterations; remaining variants: {details}.",
            stage=current.stage,
        )
    return current


def _propagate_one_iteration(
    module: IRModule,
    *,
    enable_caller_output_demand: bool,
) -> IRModule:
    """Materialize one CP-SAT-selected layout layer."""

    verify_module(module)
    users = _user_map(module)
    calls = _calls_by_callee(module)
    candidates = _collect_candidate_layouts(
        module,
        users=users,
        calls=calls,
        enable_caller_output_demand=enable_caller_output_demand,
    )
    layouts = _select_layouts(module, candidates, users, calls)
    if not layouts:
        return module

    occupied = {node.id for node in module.nodes}
    node_map = module.node_map
    # Caller-demand candidates carry a symbolic id while planning.  Allocate
    # the concrete callee-local producer only for the selected variant.
    for name, layout in tuple(layouts.items()):
        outputs: dict[int, _OutputLayout] = {}
        for index, item in layout.outputs.items():
            if item.source_pack:
                packed_id = _fresh_id(
                    f"{item.source_id}.boundary_pack", occupied)
                occupied.add(packed_id)
                item = replace(item, packed_id=packed_id)
            outputs[index] = item
        layouts[name] = replace(layout, outputs=outputs)

    # Plan raw typed projections before rewriting call sites, so a later call
    # can consume a previous call's packed result without Pack(Unpack(...)).
    raw_projection_ids, projection_layouts = _plan_packed_projections(module, layouts, occupied, node_map)

    (
        removed_substitutions,
        removed_owners,
        parameter_types,
        packed_input_views,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        output_replacements,
    ) = _plan_packed_boundary_views(layouts, module, node_map, users, occupied)

    # Fold a matching caller transform over the compatibility view emitted
    # for a newly transformed tuple field.
    for node in module.nodes:
        if len(node.inputs) != 1:
            continue
        raw_id = raw_projection_ids.get(node.inputs[0])
        if raw_id is None:
            continue
        output = projection_layouts[node.inputs[0]]
        if (
            node.op == output.source_op
            and node.type == output.packed_type
            and node.attrs == output.pack_attrs
        ):
            removed_substitutions[node.id] = raw_id
            removed_owners[node.id] = raw_id

    source_packs = _plan_source_packs(layouts)

    function_output_roots = {output for function in module.functions for output in function.outputs}
    nodes = _rewrite_packed_boundary_nodes(
        source_packs,
        removed_substitutions,
        removed_owners,
        module,
        packed_input_views,
        parameter_types,
        raw_parameter_restores,
        layouts,
        raw_projection_ids,
        projection_layouts,
        node_map,
        occupied,
        users,
        function_output_roots,
        raw_parameter_use_nodes,
    )

    functions = _rewritten_functions(module, layouts)
    functions = tuple(replace(
        function,
        outputs=tuple(
            _resolve(
                output_replacements.get(
                    (function.name, index),
                    raw_parameter_restores[output].id
                    if output in raw_parameter_restores else output,
                ),
                removed_substitutions,
            )
            for index, output in enumerate(function.outputs)
        ),
        attrs={
            **dict(function.attrs),
            **({
                "function_boundary_layout": {
                    "inputs": tuple(sorted(layouts[function.name].inputs)),
                    "outputs": tuple(sorted(layouts[function.name].outputs)),
                }
            } if function.name in layouts else {}),
        },
    ) for function in functions)

    points = tuple(
        replace(point, owner=_resolve(point.owner, removed_owners))
        if point.owner in removed_owners else point
        for point in module.selection_points
    )
    choices = dict(module.metadata.get("function_boundary_layout_choices", {}))
    for function_name in layouts:
        choices.pop(function_name, None)
    decisions = list(module.metadata.get("function_boundary_layout_decisions", ()))
    decisions.extend(
        {
            "function": function_name,
            "candidate": layout.candidate_id,
            "solver": "ortools-cp-sat",
        }
        for function_name, layout in sorted(layouts.items())
    )
    metadata = dict(module.metadata)
    if choices:
        metadata["function_boundary_layout_choices"] = choices
    else:
        metadata.pop("function_boundary_layout_choices", None)
    metadata["function_boundary_layout_decisions"] = tuple(decisions)
    return verify_module(replace(
        module,
        nodes=tuple(nodes),
        functions=functions,
        selection_points=points,
        metadata=metadata,
    ))


__all__ = ["propagate_function_boundary_layouts"]
