# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Discovery."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import Function, IRModule, Node, TensorLayout
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.ops.core import get_definition
from flagmega.ir.ops.tensors.pack import normalize_axes
from flagmega.ir.types import data_type_to_data
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.passes.functions.packed_boundary.solve import _filter_inapplicable_inputs
from flagmega.passes.functions.packed_boundary.types import (
    _FunctionLayout,
    _InputLayout,
    _inverse_transform,
    _layout_key,
    _OutputLayout,
)
from flagmega.passes.vectorize.contracts import is_transient_vectorization_boundary, retained_vectorization_roots


def _collect_candidate_layouts(
    module: IRModule,
    *,
    users: dict[str, tuple[Node, ...]] | None = None,
    calls: dict[str, tuple[Node, ...]] | None = None,
    enable_caller_output_demand: bool = True,
) -> dict[str, tuple[_FunctionLayout, ...]]:
    users = _user_map(module) if users is None else users
    calls = _calls_by_callee(module) if calls is None else calls
    result: dict[str, tuple[_FunctionLayout, ...]] = {}
    for function in module.functions:
        function_calls = calls.get(function.name, ())
        if function.name == module.entry or not function_calls:
            continue
        internal = _discover_internal_layout(module, function, users)
        internal = _filter_inapplicable_inputs(module, internal, function_calls)
        identity = _FunctionLayout(
            function, {}, {}, candidate_id="identity", is_identity=True)
        variants = [identity]
        if internal.inputs or internal.outputs:
            variants.append(internal)
        for call in function_calls if enable_caller_output_demand else ():
            demanded = _discover_caller_output_demand(
                module, function, call, users)
            if not demanded:
                continue
            # nncase keeps an already discovered internal output contract and
            # fills only previously empty output ports from caller demand.
            outputs = dict(internal.outputs)
            for index, item in demanded.items():
                outputs.setdefault(index, item)
            variant = _FunctionLayout(
                function,
                dict(internal.inputs),
                outputs,
                candidate_id=f"caller:{call.id}",
            )
            variant = _filter_inapplicable_inputs(
                module, variant, function_calls)
            if variant.inputs or variant.outputs:
                variants.append(variant)
        distinct: list[_FunctionLayout] = []
        keys: set[object] = set()
        for variant in sorted(
            variants,
            key=lambda value: (not value.is_identity, value.candidate_id),
        ):
            key = _layout_key(variant)
            if key in keys:
                continue
            keys.add(key)
            distinct.append(variant)
        if len(distinct) > 1:
            result[function.name] = tuple(distinct)
    return result


def _discover_internal_layout(
    module: IRModule,
    function: Function,
    users: dict[str, tuple[Node, ...]],
) -> _FunctionLayout:
    owned = {node.id for node in function_nodes(module, function)}
    retained_roots = retained_vectorization_roots(module)
    inputs: dict[int, _InputLayout] = {}
    for index, parameter_id in enumerate(function.parameters):
        parameter = module.node_map[parameter_id]
        candidates = tuple(
            node
            for node in users.get(parameter_id, ())
            if node.id in owned
            and node.op in {
                "tensors.pack",
                "tensors.unpack",
                "tensors.permute",
            }
            and node.metadata.get("boundary_layout") != "raw_parameter_restore"
            and not is_transient_vectorization_boundary(
                module, node, retained_roots=retained_roots)
        )
        if not candidates:
            continue
        first = candidates[0]
        different = any(
            node.op != first.op
            or node.attrs != first.attrs
            or node.type != first.type
            for node in candidates[1:]
        )
        if different:
            first = _compatible_final_axis_pack(parameter, candidates)
            if first is None:
                continue
        restore_op, restore_attrs = _inverse_transform(first, parameter)
        inputs[index] = _InputLayout(
            index,
            parameter_id,
            first.type,
            dict(first.attrs),
            frozenset(node.id for node in candidates),
            parameter.type,
            restore_attrs,
            first.op,
            restore_op,
            frozenset(node.id for node in candidates if node.type != first.type),
        )

    outputs: dict[int, _OutputLayout] = {}
    for index, output_id in enumerate(function.outputs):
        output = module.node_map[output_id]
        if output.op not in {
            "tensors.unpack",
            "tensors.permute",
            "tensors.bitcast",
        } or len(output.inputs) != 1:
            continue
        if output.metadata.get("boundary_layout") == "packed_output":
            # A caller-demand source transform is already the selected ABI,
            # not a fresh internal transform to hoist in reverse.
            continue
        if is_transient_vectorization_boundary(
            module, output, retained_roots=retained_roots
        ):
            # Schedule-only Pack/Unpack expressions disappear before TIR.
            # Moving them into a reusable ABI would leave vector formals and
            # results after their compute has returned to the scalar semantic
            # operation.
            continue
        # Removing the view is safe only when it is a pure function boundary;
        # otherwise internal logical consumers still require it.
        if users.get(output.id):
            continue
        packed = module.node_map[output.inputs[0]]
        source_op, source_attrs = _inverse_transform(output, packed)
        outputs[index] = _OutputLayout(
            index,
            output.id,
            packed.id,
            output.type,
            packed.type,
            dict(output.attrs),
            source_attrs,
            output.id,
            source_op=source_op,
            restore_op=output.op,
        )
    return _FunctionLayout(function, inputs, outputs)


def _discover_caller_output_demand(
    module: IRModule,
    function: Function,
    call: Node,
    users: dict[str, tuple[Node, ...]],
) -> dict[int, _OutputLayout]:
    retained_roots = retained_vectorization_roots(module)
    values: dict[int, str] = {}
    if len(function.outputs) == 1:
        values[0] = call.id
    else:
        for user in users.get(call.id, ()):
            if user.op != "builtin.get_item" or len(user.inputs) != 1:
                continue
            index = int(user.attrs["index"])
            if 0 <= index < len(function.outputs):
                values[index] = user.id

    outputs: dict[int, _OutputLayout] = {}
    for index, value_id in values.items():
        demands = tuple(
            user
            for user in users.get(value_id, ())
            if user.op in {
                "tensors.pack",
                "tensors.unpack",
                "tensors.permute",
                "tensors.bitcast",
            }
            and len(user.inputs) == 1
            # Compatibility views were inserted to preserve old users, not
            # to request a new ABI. Treating them as fresh demand makes two
            # callers' inverse views repeatedly undo the selected layout.
            and user.metadata.get("boundary_layout") != "logical_view"
            and not is_transient_vectorization_boundary(
                module, user, retained_roots=retained_roots)
        )
        if not demands:
            continue
        first = demands[0]
        # One call contributes one ABI variant. As in nncase, deterministic
        # node/user order chooses the first direct demand for each tuple port;
        # other consumers retain the caller-side compatibility view.
        source_id = function.outputs[index]
        source = module.node_map[source_id]
        restore_op, restore_attrs = _inverse_transform(first, source)
        outputs[index] = _OutputLayout(
            index=index,
            unpack_id=None,
            packed_id=f"{source_id}.boundary_pack",
            logical_type=source.type,
            packed_type=first.type,
            unpack_attrs=restore_attrs,
            pack_attrs=dict(first.attrs),
            source_id=source_id,
            source_pack=True,
            source_op=first.op,
            restore_op=restore_op,
        )
    return outputs


def _compatible_final_axis_pack(parameter, candidates):
    """Prove one dense scalar order for differently factored packet consumers."""
    source = tensor_of(parameter.type)
    if source.rank == 0 or source.layout != TensorLayout():
        return None
    for node in candidates:
        if node.op != "tensors.pack":
            return None
        axes = node.attrs.get("axes", (node.attrs.get("axis", -1),) * len(node.attrs["lanes"]))
        if any(axis != source.rank - 1 for axis in normalize_axes(axes, source.rank)):
            return None
    first = max(candidates, key=lambda node: tensor_of(node.type).dtype.itemsize)
    canonical = replace(parameter, type=first.type)
    bitcast = get_definition("tensors.bitcast")
    for node in candidates:
        attrs = {"dtype": data_type_to_data(tensor_of(node.type).dtype)}
        try:
            inferred = bitcast.infer_type((canonical,), attrs)
        except IRSchemaError:
            return None
        if inferred != node.type or bitcast.zero_copy_input_index((canonical,), attrs, inferred) != 0:
            return None
    return first


def _calls_by_callee(module: IRModule) -> dict[str, tuple[Node, ...]]:
    result: dict[str, list[Node]] = {}
    live = {
        node.id
        for function in module.functions
        for node in function_nodes(module, function)
    }
    for node in module.nodes:
        if node.id in live and node.op == "builtin.call":
            result.setdefault(str(node.attrs["callee"]), []).append(node)
    return {name: tuple(values) for name, values in result.items()}


def _user_map(module: IRModule) -> dict[str, tuple[Node, ...]]:
    values: dict[str, list[Node]] = {node.id: [] for node in module.nodes}
    for node in module.nodes:
        for input_id in dict.fromkeys(node.inputs):
            values[input_id].append(node)
    return {node_id: tuple(users) for node_id, users in values.items()}
