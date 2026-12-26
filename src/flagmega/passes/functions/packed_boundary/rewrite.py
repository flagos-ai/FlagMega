# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.ir import PURE, Function, IRModule, Node
from flagmega.passes.functions.packed_boundary.calls import (
    _needs_logical_projection,
    _resolve,
    _rewrite_packed_call,
)

if TYPE_CHECKING:
    from flagmega.passes.functions.packed_boundary.types import _FunctionLayout


def _rewrite_packed_boundary_nodes(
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
):
    nodes: list[Node] = []
    unpack_attrs = {
        item.parameter_id: item.restore_attrs
        for layout in layouts.values() for item in layout.inputs.values()
        if item.restore_op == "tensors.unpack"
    }

    def append_projection_source_packs(node, raw, output):
        for source_pack in source_packs.get(node.id, ()):
            if (source_pack.type == output.packed_type
                    and source_pack.op == output.source_op
                    and source_pack.attrs == output.pack_attrs):
                # A forwarded packed call result already implements this
                # caller-demand transform. Resolve the outer function's
                # output to it instead of leaving a never-emitted helper.
                removed_substitutions[source_pack.id] = raw.id
                removed_owners[source_pack.id] = raw.id
            else:
                nodes.append(replace(source_pack, inputs=(node.id,)))

    def projection_needs_source_view(node, output):
        return any(pack.type != output.packed_type or pack.op != output.source_op or pack.attrs != output.pack_attrs
                   for pack in source_packs.get(node.id, ()))

    for node in module.nodes:
        node = packed_input_views.get(node.id, node)
        if node.id in removed_substitutions:
            continue
        if node.id in parameter_types:
            nodes.append(replace(
                node,
                type=parameter_types[node.id],
                metadata={
                    **dict(node.metadata),
                    "boundary_layout": "packed",
                    "introduced_by": "FunctionBoundaryLayoutPropagation",
                    **({"boundary_unpack_attrs": unpack_attrs[node.id]} if node.id in unpack_attrs else {}),
                },
            ))
            if node.id in raw_parameter_restores:
                nodes.append(raw_parameter_restores[node.id])
            for source_pack in source_packs.get(node.id, ()):
                source_input = (
                    raw_parameter_restores[node.id].id
                    if node.id in raw_parameter_restores else node.id
                )
                nodes.append(replace(source_pack, inputs=(source_input,)))
            continue
        if node.op == "builtin.call" and str(node.attrs["callee"]) in layouts:
            _rewrite_packed_call(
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
            )
            continue
        if node.id in raw_projection_ids:
            output = projection_layouts[node.id]
            raw = Node(
                raw_projection_ids[node.id],
                "builtin.get_item",
                node.inputs,
                output.packed_type,
                PURE,
                node.attrs,
                {
                    **dict(node.metadata),
                    "introduced_by": "FunctionBoundaryLayoutPropagation",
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
            continue
        rewritten = replace(
            node,
            inputs=tuple(
                raw_parameter_restores[value].id
                if value in raw_parameter_restores
                and node.id in raw_parameter_use_nodes[value]
                else _resolve(value, removed_substitutions)
                for value in node.inputs
            ),
        )
        nodes.append(rewritten)
        for source_pack in source_packs.get(node.id, ()):
            nodes.append(replace(source_pack, inputs=(rewritten.id,)))
    return nodes


def _rewritten_functions(
    module: IRModule,
    layouts: dict[str, _FunctionLayout],
) -> tuple[Function, ...]:
    return tuple(
        replace(
            function,
            outputs=tuple(
                layouts[function.name].outputs[index].packed_id
                if function.name in layouts and index in layouts[function.name].outputs
                else output
                for index, output in enumerate(function.outputs)
            ),
        )
        for function in module.functions
    )


def _sanitize_name(value: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in value)
