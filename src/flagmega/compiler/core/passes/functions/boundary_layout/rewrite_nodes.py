# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rewrite nodes."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.distributed.materialize.realization import (
    DistributedReshardRealization,
    DistributedReshardSourceKind,
    DistributedReshardUsageKind,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_adapters import (
    _make_adapter_node,
    _make_compatibility_view,
    _resolve,
)
from flagmega.compiler.core.passes.functions.boundary_layout.rewrite_calls import _rewrite_call_boundary
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _DISTRIBUTED_ADAPTERS as _DISTRIBUTED_ADAPTERS,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _classify_types as _classify_types
from flagmega.compiler.core.passes.functions.boundary_layout.verify import (
    _needs_logical_projection as _needs_logical_projection,
)
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _realization_op as _realization_op
from flagmega.compiler.core.passes.functions.boundary_layout.verify import _source_kind as _source_kind
from flagmega.errors import IRVerificationError
from flagmega.ir import Node


def _rewrite_distributed_boundary_nodes(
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
):
    nodes: list[Node] = []

    def append_projection_source_helpers(original, raw, output):
        for helper in source_helpers.get(original.id, ()):
            if helper.type == output.abi_type:
                # A nested call's selected ABI is already the outer result's
                # requested distribution. Retain that actual producer rather
                # than referencing an adapter omitted by the projection path.
                removed_substitutions[helper.id] = raw.id
                removed_owners[helper.id] = raw.id
            else:
                nodes.append(helper)

    def projection_needs_source_view(original, output):
        return any(helper.type != output.abi_type for helper in source_helpers.get(original.id, ()))

    for original in module.nodes:
        if original.id in removed_substitutions:
            continue
        original = narrowed_raw_views.get(original.id, original)

        if original.id in parameter_layouts:
            item = parameter_layouts[original.id]
            nodes.append(replace(
                original,
                type=item.target_type,
                metadata={
                    **dict(original.metadata),
                    "boundary_layout": "distributed",
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                },
            ))
            if original.id in raw_parameter_restores:
                nodes.append(raw_parameter_restores[original.id])
            nodes.extend(source_helpers.get(original.id, ()))
            continue

        if original.op == "builtin.call" and str(original.attrs["callee"]) in layouts:
            _rewrite_call_boundary(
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
            )
            continue

        if original.id in raw_projection_ids:
            output = projection_layouts[original.id]
            projection_inputs = tuple(
                tuple_raw_call_ids.get(value, _resolve(value, removed_substitutions))
                for value in original.inputs
            )
            raw = replace(
                original,
                id=raw_projection_ids[original.id],
                inputs=projection_inputs,
                type=output.abi_type,
                metadata={
                    **dict(original.metadata),
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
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
            continue

        # A non-selected distributed use of a promoted parameter reshards
        # directly from the new ABI.  It is not a raw logical use and must not
        # take a detour through the compatibility restore.
        if (
            original.op in _DISTRIBUTED_ADAPTERS
            and len(original.inputs) == 1
            and original.inputs[0] in parameter_layouts
        ):
            parameter_layout = parameter_layouts[original.inputs[0]]
            realization = _classify_types(
                parameter_layout.target_type,
                original.type,
                DistributedReshardSourceKind.FUNCTION_PARAMETER,
                DistributedReshardUsageKind.INTERNAL,
                realization_policy,
            )
            if realization is DistributedReshardRealization.UNSUPPORTED:
                raise IRVerificationError(
                    f"Cannot realize promoted distributed parameter "
                    f"{parameter_layout.target_type!r} -> {original.type!r}.",
                    stage=module.stage,
                    node_id=original.id,
                )
            nodes.append(replace(
                original,
                op=_realization_op(realization),
                inputs=(parameter_layout.parameter_id,),
                attrs={"new_type": original.type},
                metadata={
                    **dict(original.metadata),
                    "introduced_by": (
                        "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                    ),
                    "boundary_layout": "direct_distributed_reshard",
                },
            ))
            nodes.extend(source_helpers.get(original.id, ()))
            continue

        rewritten = replace(
            original,
            inputs=tuple(
                raw_parameter_restores[value].id
                if (
                    value in raw_parameter_restores
                    and original.id in raw_parameter_use_nodes[value]
                )
                else _resolve(value, removed_substitutions)
                for value in original.inputs
            ),
        )
        nodes.append(rewritten)
        nodes.extend(source_helpers.get(original.id, ()))
    return nodes


def _plan_source_helpers(layouts, node_map, raw_parameter_restores, constants, realization_policy):
    source_helpers: dict[str, list[Node]] = {}
    for function_name, layout in layouts.items():
        for output in layout.outputs.values():
            if not output.source_transform:
                continue
            assert output.abi_id is not None
            source = node_map[output.source_id]
            helper_input = (
                raw_parameter_restores[output.source_id].id
                if output.source_id in raw_parameter_restores
                else output.source_id
            )
            source_helpers.setdefault(output.source_id, []).append(
                _make_adapter_node(
                    output.abi_id,
                    helper_input,
                    output.logical_type,
                    output.abi_type,
                    _source_kind(source, constants),
                    DistributedReshardUsageKind.INTERNAL,
                    realization_policy,
                    metadata={
                        "introduced_by": (
                            "PropagatePostAutoDistributedFunctionBoundaryLayouts"
                        ),
                        "boundary_layout": "distributed_output_abi",
                        "callee": function_name,
                        "output_index": output.index,
                    },
                )
            )
    return source_helpers


def _rewrite_function_signatures(module, layouts, raw_parameter_restores, removed_substitutions):
    functions = []
    # A published entry ABI names entry node ids; boundary relayout can rename
    # them, so record the entry redirect and apply it to the contract below.
    entry_output_redirects: dict[str, str] = {}
    for function in module.functions:
        layout = layouts.get(function.name)
        outputs = []
        for index, output_id in enumerate(function.outputs):
            if layout is not None and index in layout.outputs:
                output_layout = layout.outputs[index]
                replacement = output_layout.abi_id
                assert replacement is not None
                if replacement in raw_parameter_restores:
                    replacement = raw_parameter_restores[replacement].id
            elif output_id in raw_parameter_restores:
                replacement = raw_parameter_restores[output_id].id
            else:
                replacement = output_id
            resolved = _resolve(replacement, removed_substitutions)
            if function.name == module.entry and resolved != output_id:
                entry_output_redirects[output_id] = resolved
            outputs.append(resolved)
        attrs = dict(function.attrs)
        if layout is not None:
            attrs["post_auto_distributed_boundary_layout"] = {
                "inputs": tuple(sorted(layout.inputs)),
                "outputs": tuple(sorted(layout.outputs)),
            }
        functions.append(replace(
            function,
            outputs=tuple(outputs),
            attrs=attrs,
        ))
    return functions, entry_output_redirects
