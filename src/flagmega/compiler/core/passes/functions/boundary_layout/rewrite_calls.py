# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite calls."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.compiler.core.passes.functions.boundary_layout.iteration import selected_call_results
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _fresh_id,
    _make_adapter_node,
    _make_compatibility_view,
    _narrow_snapshot_owner_demand,
    _resolve,
    _result_type_after_layout,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _InputLayout as _InputLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _needs_logical_projection as _needs_logical_projection,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _OutputLayout as _OutputLayout
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _source_kind as _source_kind
from flagmega.errors import IRVerificationError
from flagmega.ir import PURE, Node, TupleType
from flagmega.ir.core.graph_walk import function_nodes


def _plan_call_result_views(module, layouts, occupied, function_output_roots, users, node_map):
    raw_projection_ids: dict[str, str] = {}
    projection_layouts: dict[str, _OutputLayout] = {}
    tuple_raw_call_ids: dict[str, str] = {}
    for node, _, output in selected_call_results(module.nodes, node_map, layouts):
        if output is None and node.id not in function_output_roots and all(
            user.op == "builtin.get_item" for user in users.get(node.id, ())
        ):
            continue
        raw_id = _fresh_id(f"{node.id}.distributed_boundary_abi", occupied)
        occupied.add(raw_id)
        if output is None:
            tuple_raw_call_ids[node.id] = raw_id
        else:
            raw_projection_ids[node.id] = raw_id
            projection_layouts[node.id] = output
    return raw_projection_ids, projection_layouts, tuple_raw_call_ids


def _plan_parameter_layouts(
    layouts,
    raw_projection_ids,
    projection_layouts,
    users,
    module,
    occupied,
    realization_policy,
    node_map,
    function_output_roots,
):
    removed_substitutions: dict[str, str] = {}
    removed_owners: dict[str, str] = {}
    parameter_layouts: dict[str, _InputLayout] = {}
    for layout in layouts.values():
        for item in layout.inputs.values():
            parameter_layouts[item.parameter_id] = item
            for adapter_id in item.adapter_ids:
                removed_substitutions[adapter_id] = item.parameter_id
                removed_owners[adapter_id] = item.parameter_id
        for output in layout.outputs.values():
            if output.internal_adapter_id is not None:
                removed_substitutions[output.internal_adapter_id] = output.source_id
                removed_owners[output.internal_adapter_id] = output.source_id

    # A caller transform that asks for the selected ABI consumes the raw call
    # directly.  Other consumers retain a compatibility reshard.
    for projection_id, raw_id in raw_projection_ids.items():
        output = projection_layouts[projection_id]
        for consumer in users.get(projection_id, ()):
            if (
                consumer.op in _DISTRIBUTED_ADAPTERS
                and len(consumer.inputs) == 1
                and consumer.type == output.abi_type
            ):
                removed_substitutions[consumer.id] = raw_id
                removed_owners[consumer.id] = raw_id

    raw_parameter_restores: dict[str, Node] = {}
    raw_parameter_use_nodes: dict[str, frozenset[str]] = {}
    narrowed_raw_views: dict[str, Node] = {}
    for function_name, layout in layouts.items():
        owned = {node.id for node in function_nodes(module, layout.function)}
        for item in layout.inputs.values():
            raw_users = frozenset(
                user.id
                for user in users.get(item.parameter_id, ())
                if user.id in owned and user.op not in _DISTRIBUTED_ADAPTERS
            )
            output_needs_logical_source = (
                item.parameter_id in layout.function.outputs
                or any(
                    output.source_id == item.parameter_id
                    for output in layout.outputs.values()
                )
            )
            if not raw_users and not output_needs_logical_source:
                continue
            restore_id = _fresh_id(
                f"{item.parameter_id}.distributed_boundary_restore", occupied)
            occupied.add(restore_id)
            raw_parameter_restores[item.parameter_id] = _make_adapter_node(
                restore_id,
                item.parameter_id,
                item.target_type,
                item.source_type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
                metadata={
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "raw_parameter_restore",
                    "callee": function_name,
                    "parameter_index": item.index,
                },
            )
            if not output_needs_logical_source:
                narrowed = _narrow_snapshot_owner_demand(
                    raw_parameter_restores[item.parameter_id],
                    item.target_type,
                    raw_users,
                    node_map,
                    users,
                    owned,
                    function_output_roots,
                )
                if narrowed is not None:
                    restore, cast, view = narrowed
                    raw_parameter_restores[item.parameter_id] = restore
                    narrowed_raw_views[cast.id] = cast
                    removed_substitutions[view.id] = cast.id
                    removed_owners[view.id] = cast.id
            raw_parameter_use_nodes[item.parameter_id] = raw_users
    return (
        removed_substitutions,
        removed_owners,
        parameter_layouts,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        narrowed_raw_views,
    )


def _rewrite_call_boundary(
    layouts,
    original,
    raw_projection_ids,
    projection_layouts,
    node_map,
    removed_substitutions,
    occupied,
    constants,
    realization_policy,
    nodes,
    module,
    tuple_raw_call_ids,
    removed_owners,
    source_helpers,
    users,
    function_output_roots,
    projection_needs_source_view,
    append_projection_source_helpers,
):
    layout = layouts[str(original.attrs["callee"])]
    arguments = list(original.inputs)
    helpers: list[Node] = []
    for index, item in layout.inputs.items():
        argument_id = arguments[index]
        projected_raw = raw_projection_ids.get(argument_id)
        if (
            projected_raw is not None
            and projection_layouts[argument_id].abi_type == item.target_type
        ):
            arguments[index] = projected_raw
            continue
        argument = node_map[argument_id]
        if argument.type == item.target_type:
            arguments[index] = _resolve(
                argument_id, removed_substitutions)
            continue
        if (
            argument.op in _DISTRIBUTED_ADAPTERS
            and len(argument.inputs) == 1
            and node_map[argument.inputs[0]].type == item.target_type
        ):
            arguments[index] = _resolve(
                argument.inputs[0], removed_substitutions)
            continue
        resolved_id = _resolve(argument_id, removed_substitutions)
        resolved = node_map.get(resolved_id, argument)
        helper_id = _fresh_id(
            f"{original.id}.arg{index}.distributed_boundary_reshard",
            occupied,
        )
        occupied.add(helper_id)
        helpers.append(_make_adapter_node(
            helper_id,
            resolved_id,
            resolved.type,
            item.target_type,
            _source_kind(resolved, constants),
            DistributedReshardUsageKind.FUNCTION_BOUNDARY,
            realization_policy,
            metadata={
                "introduced_by": (
                    "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                ),
                "callee": layout.function.name,
                "parameter_index": index,
            },
        ))
        arguments[index] = helper_id
    nodes.extend(helpers)
    rewritten_call = replace(
        original,
        inputs=tuple(_resolve(argument, removed_substitutions) for argument in arguments),
        type=_result_type_after_layout(module, layout),
        metadata={
            **dict(original.metadata),
            "introduced_by": (
                "PropagatePostAutoDistributedFunctionBoundaryLayouts"
            ),
        },
    )
    if original.id in tuple_raw_call_ids:
        raw_call = replace(
            rewritten_call,
            id=tuple_raw_call_ids[original.id],
            metadata={
                **dict(rewritten_call.metadata),
                "boundary_layout": "distributed_abi",
            },
        )
        nodes.append(raw_call)
        wrapper_fields = []
        assert isinstance(original.type, TupleType)
        assert isinstance(raw_call.type, TupleType)
        for field_index, (raw_type, logical_type) in enumerate(zip(
            raw_call.type.fields, original.type.fields, strict=True
        )):
            field_id = _fresh_id(
                f"{original.id}.distributed_boundary_field{field_index}",
                occupied,
            )
            occupied.add(field_id)
            nodes.append(Node(
                field_id,
                "builtin.get_item",
                (raw_call.id,),
                raw_type,
                PURE,
                {"index": field_index},
                {
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "distributed_abi",
                },
            ))
            output_layout = layout.outputs.get(field_index)
            if output_layout is None or raw_type == logical_type:
                wrapper_fields.append(field_id)
                continue
            if not output_layout.restore_at_caller:
                raise IRVerificationError(
                    f"Irreversible output {field_index} of call "
                    f"{original.id!r} has a direct tuple consumer.",
                    stage=module.stage,
                    node_id=original.id,
                )
            logical_id = _fresh_id(
                f"{field_id}.logical", occupied)
            occupied.add(logical_id)
            nodes.append(_make_adapter_node(
                logical_id,
                field_id,
                raw_type,
                logical_type,
                DistributedReshardSourceKind.INTERNAL,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
                metadata={
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "logical_view",
                },
            ))
            wrapper_fields.append(logical_id)
        nodes.append(Node(
            original.id,
            "builtin.tuple",
            tuple(wrapper_fields),
            original.type,
            PURE,
            {},
            {
                **dict(original.metadata),
                "introduced_by": (
                    "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                ),
                "boundary_layout": "logical_tuple_view",
            },
        ))
        removed_owners[original.id] = raw_call.id
        nodes.extend(source_helpers.get(original.id, ()))
        return
    if original.id not in raw_projection_ids:
        nodes.append(rewritten_call)
        nodes.extend(source_helpers.get(original.id, ()))
        return
    output = projection_layouts[original.id]
    raw = replace(
        rewritten_call,
        id=raw_projection_ids[original.id],
        type=output.abi_type,
        metadata={
            **dict(rewritten_call.metadata),
            "boundary_layout": "distributed_abi",
        },
    )
    nodes.append(raw)
    if _needs_logical_projection(
        original,
        output,
        users,
        removed_substitutions,
        layouts,
        function_output_roots,
    ) or projection_needs_source_view(original, output):
        nodes.append(_make_compatibility_view(
            original,
            raw.id,
            output,
            realization_policy,
        ))
    else:
        removed_substitutions[original.id] = raw.id
        removed_owners[original.id] = raw.id
    append_projection_source_helpers(original, raw, output)
