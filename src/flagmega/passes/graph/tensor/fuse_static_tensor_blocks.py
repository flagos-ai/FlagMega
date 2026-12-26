# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse static BF16 tensor blocks while preserving their rounding boundaries."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from heapq import heapify, heappop, heappush

from flagmega.ir import DType, TensorLayout, TensorType, verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.rules.neutral.helpers.utility import make_node


def _matches(node, op):
    return node.op == op and node.effect.is_pure and not has_ops(node.attrs)


def _shape(node):
    value = node.type
    if (isinstance(value, TensorType) and value.dtype == DType.BFLOAT16 and value.layout == TensorLayout()
            and all(dim.is_fixed and dim.fixed_value > 0 for dim in value.shape)):
        return tuple(dim.fixed_value for dim in value.shape)
    return ()


def _commuted(node, nodes):
    lhs, rhs = (nodes[value] for value in node.inputs)
    return ((lhs, rhs), (rhs, lhs))


def _broadcast_row(node, shape, nodes):
    if _matches(node, "tensors.broadcast_to") and _shape(node) == shape:
        source = nodes[node.inputs[0]]
        if _shape(source) in ((shape[-1],), (1, shape[-1])):
            return source
    return None


def _gated_add(node, nodes, uses):
    shape = _shape(node)
    if not _matches(node, "math.add") or len(shape) != 2:
        return None
    for residual, product in _commuted(node, nodes):
        if not _matches(product, "math.mul") or uses[product.id] != 1:
            continue
        for update, broadcast in _commuted(product, nodes):
            gate = _broadcast_row(broadcast, shape, nodes)
            if gate is not None:
                return (residual, update, gate), (product, broadcast)
    return None


def _normalized_rotary(node, nodes, uses):
    if not _matches(node, "nn.rotary_pairs") or len(_shape(node)) != 3:
        return None
    norm = nodes[node.inputs[0]]
    if (_matches(norm, "nn.row_normalize") and len(norm.inputs) == 2
            and norm.attrs["mode"] == "rms" and not norm.attrs.get("apply_silu") and uses[norm.id] == 1):
        return norm
    return None


def _depends_on(inputs, outputs, nodes):
    pending = [value.id for value in inputs]
    seen = set()
    while pending:
        value = pending.pop()
        if value in outputs:
            return True
        if value not in seen:
            seen.add(value)
            pending.extend(nodes[value].inputs)
    return False


def _ordered_live_nodes(ordered, possibly_dead, exports):
    """Stable Kahn order, followed by DCE of the matched pure intermediates."""
    users = defaultdict(list)
    remaining = Counter()
    for index, node in enumerate(ordered):
        remaining[index] = len(node.inputs)
        for value in node.inputs:
            users[value].append(index)
    ready = [index for index, count in remaining.items() if count == 0]
    heapify(ready)
    sorted_nodes = []
    while ready:
        index = heappop(ready)
        node = ordered[index]
        sorted_nodes.append(node)
        for user in users[node.id]:
            remaining[user] -= 1
            if remaining[user] == 0:
                heappush(ready, user)
    if len(sorted_nodes) != len(ordered):
        raise ValueError("Static tensor fusion introduced an IR cycle.")

    uses = Counter(exports)
    uses.update(value for node in sorted_nodes for value in node.inputs)
    live = []
    for node in reversed(sorted_nodes):
        if node.id in possibly_dead and not uses[node.id] and node.effect.is_pure:
            uses.subtract(node.inputs)
        else:
            live.append(node)
    return tuple(reversed(live))


def fuse_static_tensor_blocks(module):
    """Form static row, rotary, and gated blocks from pure high-level calls."""
    if module.dialect != "high_level":
        return module
    exports = [value for function in module.functions for value in (*function.parameters, *function.outputs)]
    selection_owners = {point.owner for point in module.selection_points}
    uses = Counter([*exports, *selection_owners])
    uses.update(value for node in module.nodes for value in node.inputs)
    nodes = dict(module.node_map)
    positions = {node.id: index for index, node in enumerate(module.nodes)}
    effects = [index for index, node in enumerate(module.nodes) if not node.effect.is_pure]
    inserted = {}
    possibly_dead = set()

    def form(family, output, inputs, dead, attrs=None):
        if output.id in selection_owners:
            return
        fused = make_node("nn." + family, output.id, inputs, attrs or {}, output.metadata)
        if fused.type == output.type:
            nodes[output.id] = fused
            possibly_dead.update(node.id for node in dead)

    form_pair = _static_tensor_pair_builder(selection_owners, nodes, positions, effects, inserted, possibly_dead)

    _fuse_static_unary_pairs(module, nodes, uses, form, form_pair)

    if not possibly_dead:
        return module
    ordered = []
    for node in module.nodes:
        if node.id in inserted:
            ordered.append(inserted[node.id])
        ordered.append(nodes[node.id])
    return verify_module(
        replace(module, nodes=_ordered_live_nodes(ordered, possibly_dead, [*exports, *selection_owners]))
    )


def _static_tensor_pair_builder(selection_owners, nodes, positions, effects, inserted, possibly_dead):
    def form_pair(family, first, second, inputs, dead, attrs):
        replaced = {first.id, second.id}
        if (len(replaced) != 2 or replaced & selection_owners
                or first.metadata.get("execution_mesh") != second.metadata.get("execution_mesh")
                or _depends_on(inputs, replaced, nodes)):
            return
        anchor = min((first.id, second.id), key=positions.__getitem__)
        # Moving a producer past an effect is unnecessary for these patterns.
        next_effect = bisect_left(effects, positions[anchor])
        if next_effect < len(effects) and effects[next_effect] < max(positions[node.id] for node in inputs):
            return

        fused_id = anchor + "_fused"
        while fused_id in nodes:
            fused_id += "_"
        fused = make_node("nn." + family, fused_id, inputs, attrs, nodes[anchor].metadata)
        if fused.type.fields != (first.type, second.type):
            return
        nodes[fused_id] = fused
        inserted[anchor] = fused
        for index, output in enumerate((first, second)):
            nodes[output.id] = make_node("builtin.get_item", output.id, (fused,), {"index": index}, output.metadata)
        possibly_dead.update(node.id for node in dead)
    return form_pair


def _fuse_static_unary_pairs(module, nodes, uses, form, form_pair):
    for original in module.nodes:
        node = nodes[original.id]
        gated = _gated_add(node, nodes, uses)
        if gated is not None:
            form("gated_residual_add", node, *gated)
        if not _matches(node, "nn.sequence_attention") or len(node.inputs) < 3:
            continue
        query, key = (nodes[value] for value in node.inputs[:2])
        if _matches(key, "tensors.concat") and len(key.inputs) == 2 and key.attrs["axis"] in (0, -3):
            key = nodes[key.inputs[1]]
        q_norm = _normalized_rotary(query, nodes, uses)
        k_norm = _normalized_rotary(key, nodes, uses)
        if (q_norm is None or k_norm is None or q_norm.attrs != k_norm.attrs
                or query.attrs != key.attrs or query.inputs[1] != key.inputs[1]):
            continue
        q, wq = (nodes[value] for value in q_norm.inputs)
        k, wk = (nodes[value] for value in k_norm.inputs)
        attrs = {name: q_norm.attrs[name] for name in ("epsilon", "round_before_weight", "weight_offset")}
        form_pair("qk_rms_norm_rope", query, key, (q, k, wq, wk, nodes[query.inputs[1]]), (q_norm, k_norm),
                  {**attrs, **query.attrs})
