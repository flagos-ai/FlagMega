# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite function boundaries and callers to the selected layout."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.core.constants import ConstnessAnalysis
from flagmega.compiler.core.passes.functions.boundary_layout.analysis import (
    _collect_candidate_layouts as _collect_candidate_layouts,
)
from flagmega.compiler.core.passes.functions.boundary_layout.analysis import _sanitize_name as _sanitize_name
from flagmega.compiler.core.passes.functions.boundary_layout.analysis import _select_layouts as _select_layouts
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import _fresh_id as _fresh_id
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _make_adapter_node as _make_adapter_node,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _make_compatibility_view as _make_compatibility_view,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _narrow_snapshot_owner_demand as _narrow_snapshot_owner_demand,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import _resolve as _resolve
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _result_type_after_layout as _result_type_after_layout,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_calls import (
    _plan_call_result_views,
    _plan_parameter_layouts,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_nodes import (
    _plan_source_helpers,
    _rewrite_distributed_boundary_nodes,
    _rewrite_function_signatures,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _calls_by_callee as _calls_by_callee
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _classify_types as _classify_types
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _FunctionLayout as _FunctionLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _InputLayout as _InputLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _needs_logical_projection as _needs_logical_projection,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _OutputLayout as _OutputLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _realization_op as _realization_op
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _source_kind as _source_kind
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _user_map as _user_map
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, verify_module
from flagmega.ir.schemas.entry_abi import redirect_entry_abi

_MAX_PLANNING_ITERATIONS = 8


def propagate_post_auto_distributed_function_boundary_layouts(
    module: IRModule,
    realization_policy,
) -> IRModule:
    """Select and propagate distributed ABIs to a fixed point."""

    current = verify_module(module)
    for iteration in range(_MAX_PLANNING_ITERATIONS):
        rewritten = _propagate_one_iteration(
            current,
            realization_policy,
            enable_caller_output_demand=iteration == 0,
        )
        if rewritten is current:
            return current
        current = rewritten

    constants = ConstnessAnalysis.analyze(current).constants
    remaining = _collect_candidate_layouts(
        current,
        realization_policy,
        constants,
        enable_caller_output_demand=False,
    )
    if remaining:
        details = ", ".join(
            f"{name}: {[candidate.candidate_id for candidate in candidates]}"
            for name, candidates in sorted(remaining.items())
        )
        raise IRVerificationError(
            "Post-AutoDistribution function-boundary planning did not "
            f"converge within {_MAX_PLANNING_ITERATIONS} iterations; "
            f"remaining variants: {details}.",
            stage=current.stage,
        )
    return current


def _propagate_one_iteration(
    module: IRModule,
    realization_policy,
    *,
    enable_caller_output_demand: bool,
) -> IRModule:
    module = verify_module(module)
    constants = ConstnessAnalysis.analyze(module).constants
    users = _user_map(module)
    calls = _calls_by_callee(module)
    candidates = _collect_candidate_layouts(
        module,
        realization_policy,
        constants,
        users=users,
        calls=calls,
        enable_caller_output_demand=enable_caller_output_demand,
    )
    layouts = _select_layouts(module, candidates, users, calls)
    if not layouts:
        return module

    occupied = {node.id for node in module.nodes}
    node_map = module.node_map

    # Allocate callee-local ABI producers only for selected caller-demand
    # variants.  Internal variants reuse the source of the stripped adapter.
    for function_name, layout in tuple(layouts.items()):
        outputs = {}
        for index, output in layout.outputs.items():
            if output.source_transform:
                abi_id = _fresh_id(
                    f"{output.source_id}.distributed_boundary_abi", occupied)
                occupied.add(abi_id)
                output = replace(output, abi_id=abi_id)
            else:
                output = replace(output, abi_id=output.source_id)
            outputs[index] = output
        layouts[function_name] = replace(layout, outputs=outputs)

    function_output_roots = {
        output for function in module.functions for output in function.outputs
    }

    # A selected output ABI needs a raw typed value at every call.  Single
    # outputs use a renamed call; tuple outputs use a renamed GetItem.  When a
    # tuple call itself has a logical consumer, preserve its old type with an
    # explicit per-field wrapper exactly like nncase's WrapOutputs.
    raw_projection_ids, projection_layouts, tuple_raw_call_ids = _plan_call_result_views(
        module, layouts, occupied, function_output_roots, users, node_map
    )

    (
        removed_substitutions,
        removed_owners,
        parameter_layouts,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        narrowed_raw_views,
    ) = _plan_parameter_layouts(
        layouts,
        raw_projection_ids,
        projection_layouts,
        users,
        module,
        occupied,
        realization_policy,
        node_map,
        function_output_roots,
    )

    source_helpers = _plan_source_helpers(layouts, node_map, raw_parameter_restores, constants, realization_policy)

    nodes = _rewrite_distributed_boundary_nodes(
        source_helpers,
        removed_substitutions,
        removed_owners,
        module,
        narrowed_raw_views,
        parameter_layouts,
        raw_parameter_restores,
        layouts,
        raw_projection_ids,
        projection_layouts,
        node_map,
        occupied,
        constants,
        realization_policy,
        tuple_raw_call_ids,
        users,
        function_output_roots,
        raw_parameter_use_nodes,
    )

    functions, entry_output_redirects = _rewrite_function_signatures(
        module, layouts, raw_parameter_restores, removed_substitutions
    )

    points = tuple(
        replace(point, owner=_resolve(point.owner, removed_owners))
        if point.owner in removed_owners else point
        for point in module.selection_points
    )
    choices = dict(module.metadata.get(
        "distributed_function_boundary_layout_choices", {}))
    for function_name in layouts:
        choices.pop(function_name, None)
    decisions = list(module.metadata.get(
        "distributed_function_boundary_layout_decisions", ()))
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
        metadata["distributed_function_boundary_layout_choices"] = choices
    else:
        metadata.pop("distributed_function_boundary_layout_choices", None)
    metadata["distributed_function_boundary_layout_decisions"] = tuple(decisions)
    entry = next(function for function in functions if function.name == module.entry)
    metadata = dict(redirect_entry_abi(
        metadata,
        entry_output_redirects,
        known_values={*(str(value) for value in entry.parameters), *(str(value) for value in entry.outputs)},
        stage=module.stage,
    ))

    return verify_module(replace(
        module,
        nodes=tuple(nodes),
        functions=tuple(functions),
        selection_points=points,
        metadata=metadata,
    ))
