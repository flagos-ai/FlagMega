# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare selected readonly projection layouts for residual streams."""

from collections import defaultdict
from dataclasses import replace

from flagmega.errors import IRSchemaError
from flagmega.ir import ExecutionMesh, NoneType, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.hc_pre import (
    _HC_COUNT,
    _HC_DOWN_TILE,
    _HC_PACKED,
    _HC_RANK,
    _HC_UP_TILE,
    _HC_WIDTH,
    _TILED_LAYOUTS,
    _TILED_U8,
)
from flagmega.passes.graph.residual.form_hc_pre_matching import _f32, _shape
from flagmega.passes.tir.lowering.weights.planar_q4 import (
    _claim_id,
    _make_planar_weights,
    planar_q4_0_weight_layout,
)
from flagmega.rules.neutral.helpers.utility import make_node


# The selected kernels share this decode geometry with their packed weight ABI.
def _q4_projection(node, shape):
    return (node.op == "math.block_scaled_matmul" and _f32(node) and _shape(node) == shape
            and node.attrs["weight_encoding"] == "Q4_0" and node.attrs["weight_block_k"] == 32
            and node.attrs.get("weight_dequant_dtype") is None and not has_ops(node.attrs))


def _hc_weight_helpers(weight, suffix, occupied):
    helpers = []

    def emit(op, label, inputs, **attrs):
        name = _claim_id(f"{weight.id}.{suffix}.{label}", occupied)
        node = make_node(op, name, inputs, attrs, {})
        helpers.append(node)
        return node

    return helpers, emit


def _pack_down_weight(weight, layout, occupied):
    if layout == "legacy":
        return _make_planar_weights(weight, "matrix", None, occupied)
    rows, _ = _shape(weight)
    if rows == _HC_RANK:
        return _make_planar_weights(weight, layout, _HC_DOWN_TILE, occupied)

    helpers, emit = _hc_weight_helpers(weight, "down_gate", occupied)
    head = emit("tensors.slice", "head", (weight,), starts=(0,), ends=(_HC_RANK,), axes=(0,))
    gates = emit("tensors.slice", "gates", (weight,), starts=(_HC_RANK,), ends=(rows,), axes=(0,))
    packed_head, head_nodes = _make_planar_weights(head, layout, _HC_DOWN_TILE, occupied)
    packed_gates, gate_nodes = _make_planar_weights(gates, layout, _HC_COUNT, occupied)
    helpers.extend((*head_nodes, *gate_nodes))
    return emit("tensors.concat", "packed", (packed_head, packed_gates), axis=0), helpers


def _pack_collapse_weight(weight, layout, occupied):
    """Group corresponding columns across streams in each physical Q4_0 tile."""
    rows, row_bytes = _shape(weight)
    cols = _HC_UP_TILE
    helpers, emit = _hc_weight_helpers(weight, "collapse", occupied)
    tiles = emit("tensors.reshape", "tiles", (weight,),
                 shape=(_HC_COUNT, _HC_WIDTH // cols, cols, row_bytes))
    by_column = emit("tensors.permute", "columns", (tiles,), axes=(1, 0, 2, 3))
    matrix = emit("tensors.reshape", "matrix", (by_column,), shape=(rows, row_bytes))
    packed, packing = _make_planar_weights(matrix, layout, _HC_COUNT * cols, occupied)
    return packed, [*helpers, *packing]


def _cofuse_q4_prologue(module):
    tuned_layout = module.metadata.get("hc_prologue_weight_layout")
    up_layout = _TILED_U8 if tuned_layout is None else tuned_layout
    down_layout = "legacy" if tuned_layout is None else tuned_layout
    if up_layout not in _TILED_LAYOUTS:
        raise IRSchemaError("Unsupported tiled HC Q4_0 weight layout.")
    nodes = module.node_map
    uses = defaultdict(set)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    occupied = set(nodes)
    replacements = {}

    _plan_q4_prologue_cofusion(module, nodes, uses, returns, replacements, positions, down_layout, occupied, up_layout)

    if not replacements:
        from flagmega.passes.graph.residual.rewrite_prefill_projections import narrow_prefill_attention_projections

        return narrow_prefill_attention_projections(module)
    result = replace(module, nodes=tuple(updated for node in module.nodes
                                         for updated in replacements.get(node.id, (node,))))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))


def _plan_q4_prologue_cofusion(module, nodes, uses, returns, replacements, positions, down_layout, occupied, up_layout):
    for collapse in module.nodes:
        if (collapse.op != "nn.hc_pre_collapse" or collapse.attrs["hc_count"] != _HC_COUNT
                or has_ops(collapse.attrs)):
            continue
        norm, up = (nodes[i] for i in collapse.inputs)
        if (not _q4_projection(up, (1, _HC_PACKED)) or uses[up.id] != {collapse.id}
                or up.id in returns or _shape(norm) != (1, _HC_PACKED)):
            continue
        head = nodes[up.inputs[0]]
        gate = nodes[head.inputs[0]] if head.op == "builtin.get_item" and head.attrs["index"] == 0 else head
        if gate.op != "nn.hc_pre_down_gate" or gate.attrs["up_rank"] != _HC_RANK or has_ops(gate.attrs):
            continue
        down = nodes[gate.inputs[0]]
        down_shape = _shape(down)
        if len(down_shape) != 2:
            continue
        rows = down_shape[1]
        if (rows not in (_HC_RANK, _HC_RANK + _HC_COUNT) or not _q4_projection(down, (1, rows))
                or down.inputs[0] != norm.id or uses[down.id] != {gate.id} or down.id in returns):
            continue
        norm_op = nodes[norm.inputs[0]] if norm.op == "builtin.get_item" and norm.attrs["index"] == 1 else norm
        if (norm_op.op != "nn.hc_pre_norm" or norm_op.attrs["hc_count"] != _HC_COUNT or has_ops(norm_op.attrs)
                or len(norm_op.inputs) != 3 or not _f32(nodes[norm_op.inputs[0]])):
            continue
        residual = not isinstance(nodes[norm_op.inputs[1]].type, NoneType)
        if norm_op.id in replacements or any(positions[use] < positions[down.id] for use in uses[norm.id]):
            continue
        updated = ()
        if residual:
            items = tuple(nodes[use] for use in uses[norm_op.id] - {norm.id})
            if (norm_op.id in returns or any(item.op != "builtin.get_item" or item.attrs["index"] != 0
                    or any(positions[use] < positions[down.id] for use in uses[item.id]) for item in items)):
                continue
            updated = items
        injection = ()
        if rows > _HC_RANK:
            items = tuple(nodes[use] for use in uses[gate.id] - {head.id})
            if (gate.id in returns or head is gate or gate.attrs["inject_in_scale"] != 0.25
                    or gate.attrs["inject_out_scale"] != 2.0
                    or any(item.op != "builtin.get_item" or item.attrs["index"] != 1 for item in items)):
                continue
            injection = items

        down_weight, up_weight = (nodes[projection.inputs[1]] for projection in (down, up))
        if any(planar_q4_0_weight_layout(module, weight.id, "matrix") != "matrix"
               for weight in (down_weight, up_weight)):
            continue
        down_planar, down_nodes = _pack_down_weight(down_weight, down_layout, occupied)
        up_planar, up_nodes = _pack_collapse_weight(up_weight, up_layout, occupied)
        task = {"execution_mesh": ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary",
                "kernel_num_warps": 4}
        fused = make_node("nn.hc_norm_down_gate", _claim_id(f"{norm_op.id}.down_gate", occupied),
                          (*[nodes[value] for value in norm_op.inputs], down_planar), {
                              "epsilon": norm_op.attrs["epsilon"], "weight_bias": norm_op.attrs["weight_bias"],
                              "down_scale": gate.attrs["down_scale"], "weight_layout": down_layout,
                          }, {**norm_op.metadata, **task})
        replaced = [(norm, 0), (head, 1), *((item, 2) for item in injection),
                    *((item, 2 + (rows > _HC_RANK)) for item in updated)]
        outputs = tuple(make_node("builtin.get_item", item.id, (fused,), {"index": index}, item.metadata)
                        for item, index in sorted(replaced, key=lambda pair: positions[pair[0].id]))
        for item in (norm_op, gate, up, *(item for item, _ in replaced)):
            replacements[item.id] = ()
        replacements[down.id] = (*down_nodes, fused, *outputs)
        replacements[collapse.id] = (*up_nodes, make_node(
            "nn.hc_up_collapse", collapse.id, (norm, head, up_planar),
            {"stream_scale": collapse.attrs["stream_scale"], "weight_layout": up_layout}, {**collapse.metadata, **task},
        ))
