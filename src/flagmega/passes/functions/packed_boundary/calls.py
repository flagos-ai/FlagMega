# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Calls."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.ir import PURE, Node
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.functions.boundary_layout.iteration import selected_call_results
from flagmega.passes.functions.packed_boundary.types import _result_type_after_layout

if TYPE_CHECKING:
    from flagmega.passes.functions.packed_boundary.types import _FunctionLayout, _OutputLayout


def _plan_packed_projections(module, layouts, occupied, node_map):
    raw_projection_ids: dict[str, str] = {}
    projection_layouts: dict[str, _OutputLayout] = {}
    for node, _, output in selected_call_results(module.nodes, node_map, layouts):
        if output is None:
            continue
        raw_id = _fresh_id(f"{node.id}.boundary_packed", occupied)
        occupied.add(raw_id)
        raw_projection_ids[node.id] = raw_id
        projection_layouts[node.id] = output
    return raw_projection_ids, projection_layouts


def _plan_packed_boundary_views(layouts, module, node_map, users, occupied):
    removed_substitutions: dict[str, str] = {}
    removed_owners: dict[str, str] = {}
    parameter_types: dict[str, object] = {}
    packed_input_views: dict[str, Node] = {}
    raw_parameter_restores: dict[str, Node] = {}
    raw_parameter_use_nodes: dict[str, frozenset[str]] = {}
    output_replacements: dict[tuple[str, int], str] = {}
    for name, layout in layouts.items():
        owned = {node.id for node in function_nodes(module, layout.function)}
        direct_raw_output_parameters = {
            item.packed_id
            for item in layout.outputs.values()
            if item.packed_id in layout.function.parameters
        }
        source_pack_parameters = {
            item.source_id
            for item in layout.outputs.values()
            if item.source_pack and item.source_id in layout.function.parameters
        }
        for item in layout.inputs.values():
            parameter_types[item.parameter_id] = item.packed_type
            for pack_id in item.pack_ids:
                if pack_id in item.view_pack_ids:
                    original = node_map[pack_id]
                    packed_input_views[pack_id] = replace(
                        original, op="tensors.bitcast", inputs=(item.parameter_id,),
                        attrs={"dtype": data_type_to_data(tensor_of(original.type).dtype)},
                        metadata={**original.metadata, "boundary_layout": "packed_input_view",
                                  "introduced_by": "FunctionBoundaryLayoutPropagation"})
                    continue
                removed_substitutions[pack_id] = item.parameter_id
                removed_owners[pack_id] = item.parameter_id
            raw_users = frozenset(
                user.id
                for user in users.get(item.parameter_id, ())
                if user.id in owned and user.id not in item.pack_ids
            )
            if (
                raw_users
                or item.parameter_id in layout.function.outputs
                or item.parameter_id in direct_raw_output_parameters
                or item.parameter_id in source_pack_parameters
            ):
                restore_id = _fresh_id(
                    f"{item.parameter_id}.boundary_restore", occupied)
                occupied.add(restore_id)
                raw_parameter_restores[item.parameter_id] = Node(
                    restore_id,
                    item.restore_op,
                    (item.parameter_id,),
                    item.logical_type,
                    PURE,
                    item.restore_attrs,
                    {
                        "introduced_by": "FunctionBoundaryLayoutPropagation",
                        "boundary_layout": "raw_parameter_restore",
                        "callee": name,
                        "parameter_index": item.index,
                    },
                )
                raw_parameter_use_nodes[item.parameter_id] = raw_users
        for item in layout.outputs.values():
            output_replacements[(name, item.index)] = (
                raw_parameter_restores[item.packed_id].id
                if item.packed_id in raw_parameter_restores
                else item.packed_id
            )
            if item.unpack_id is not None:
                removed_substitutions[item.unpack_id] = item.packed_id
                removed_owners[item.unpack_id] = item.packed_id
    return (
        removed_substitutions,
        removed_owners,
        parameter_types,
        packed_input_views,
        raw_parameter_restores,
        raw_parameter_use_nodes,
        output_replacements,
    )


def _plan_source_packs(layouts):
    source_packs: dict[str, list[Node]] = {}
    for name, layout in layouts.items():
        for item in layout.outputs.values():
            if not item.source_pack:
                continue
            source_packs.setdefault(item.source_id, []).append(Node(
                item.packed_id,
                item.source_op,
                (item.source_id,),
                item.packed_type,
                PURE,
                item.pack_attrs,
                {
                    "introduced_by": "FunctionBoundaryLayoutPropagation",
                    "boundary_layout": "packed_output",
                    "callee": name,
                    "output_index": item.index,
                },
            ))
    return source_packs


def _rewrite_packed_call(
    layouts,
    node,
    raw_projection_ids,
    projection_layouts,
    removed_substitutions,
    node_map,
    occupied,
    nodes,
    module,
    users,
    function_output_roots,
    projection_needs_source_view,
    removed_owners,
    append_projection_source_packs,
):
    layout = layouts[str(node.attrs["callee"])]
    helpers: list[Node] = []
    arguments = list(node.inputs)
    for index, item in layout.inputs.items():
        original_argument_id = arguments[index]
        raw_id = raw_projection_ids.get(original_argument_id)
        if raw_id is not None and projection_layouts[original_argument_id].packed_type == item.packed_type:
            arguments[index] = raw_id
            continue
        argument_id = _resolve(original_argument_id, removed_substitutions)
        # A projection may already have been rewritten earlier in the
        # node list. Its type is known by the precomputed plan even
        # though the helper does not exist in the original node_map.
        if argument_id in raw_projection_ids.values():
            arguments[index] = argument_id
            continue
        argument = node_map[argument_id]
        if argument.type == item.packed_type:
            arguments[index] = argument_id
        elif (
            argument.op == item.restore_op
            and argument.attrs == item.restore_attrs
            and node_map[argument.inputs[0]].type == item.packed_type
        ):
            arguments[index] = argument.inputs[0]
        else:
            helper_id = _fresh_id(
                f"{node.id}.arg{index}.boundary_pack", occupied)
            occupied.add(helper_id)
            helper_type = get_definition(item.transform_op).infer_type(
                (argument,), item.pack_attrs)
            if helper_type != item.packed_type:
                # Discovery proves the callee contract, but this call
                # may carry an incompatible symbolic/alternate layout.
                # Keep the original function untouched rather than
                # fabricating a coercion.
                raise ValueError(
                    f"Call {node.id!r} argument {index} cannot satisfy the unique "
                    f"packed boundary of @{layout.function.name}."
                )
            helper = Node(
                helper_id,
                item.transform_op,
                (argument_id,),
                helper_type,
                PURE,
                item.pack_attrs,
                {
                    "introduced_by": "FunctionBoundaryLayoutPropagation",
                    "callee": layout.function.name,
                    "parameter_index": index,
                },
            )
            helpers.append(helper)
            arguments[index] = helper_id
    nodes.extend(helpers)
    rewritten_call = replace(
        node,
        # Output-only ABI rewrites may remove a previous call's
        # compatibility view even when this callee's inputs did not
        # change. Resolve every argument, not just layout.inputs.
        inputs=tuple(_resolve(value, removed_substitutions) for value in arguments),
        type=_result_type_after_layout(module, layout),
        metadata={
            **dict(node.metadata),
            "introduced_by": "FunctionBoundaryLayoutPropagation",
        },
    )
    if node.id not in raw_projection_ids:
        nodes.append(rewritten_call)
        return
    output = projection_layouts[node.id]
    raw = replace(
        rewritten_call,
        id=raw_projection_ids[node.id],
        type=output.packed_type,
        metadata={
            **dict(rewritten_call.metadata),
            "boundary_layout": "packed",
        },
    )
    nodes.append(raw)
    if _needs_logical_projection(
        node, users, removed_substitutions, layouts, function_output_roots
    ) or projection_needs_source_view(node, output):
        nodes.append(Node(
            node.id,
            output.restore_op,
            (raw.id,),
            output.logical_type,
            PURE,
            output.unpack_attrs,
            {
                **dict(node.metadata),
                "introduced_by": "FunctionBoundaryLayoutPropagation",
                "boundary_layout": "logical_view",
            },
        ))
    else:
        removed_substitutions[node.id] = raw.id
        removed_owners[node.id] = raw.id
    append_projection_source_packs(node, raw, output)


def _needs_logical_projection(
    projection: Node,
    users: dict[str, tuple[Node, ...]],
    substitutions: dict[str, str],
    layouts: dict[str, _FunctionLayout],
    function_output_roots: set[str],
) -> bool:
    if projection.id in function_output_roots:
        return True
    for user in users.get(projection.id, ()):
        if user.id in substitutions:
            continue
        if user.op == "builtin.call":
            layout = layouts.get(str(user.attrs["callee"]))
            if layout is not None:
                positions = tuple(
                    index for index, value in enumerate(user.inputs)
                    if value == projection.id
                )
                if positions and all(index in layout.inputs for index in positions):
                    continue
        return True
    return False


def _resolve(value: str | None, substitutions: dict[str, str]) -> str | None:
    while value in substitutions:
        replacement = substitutions[value]
        if replacement == value:
            break
        value = replacement
    return value


def _fresh_id(stem: str, occupied: set[str]) -> str:
    if stem not in occupied:
        return stem
    index = 1
    while f"{stem}.{index}" in occupied:
        index += 1
    return f"{stem}.{index}"
