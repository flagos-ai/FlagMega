# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Join the small per-token steps between a prefill chunk's projections, so each row is read once."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DType, TensorType, logical_type, verify_module
from flagmega.ir.core.graph_walk import function_nodes
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.token_rows import GATE_DOT_TOKENS
from flagmega.rules.neutral.helpers.utility import make_node

_MIN_TOKENS = 16


def _shape(value):
    value = value if isinstance(value, TensorType) else logical_type(value.type)
    if not isinstance(value, TensorType) or not all(dim.is_fixed for dim in value.shape):
        return ()
    return tuple(dim.fixed_value for dim in value.shape)


def _fp16_projection(node):
    return node.op == "math.block_scaled_matmul" and node.attrs.get("activation_quantization") == "fp16_operands"


def form_token_rows(module):
    nodes = module.node_map
    uses = defaultdict(set)
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    fused = {}

    def private(node, op):
        return node.op == op and len(uses[node.id]) == 1 and node.id not in returns and not has_ops(node.attrs)

    def source(node, index=0):
        return nodes[node.inputs[index]]

    def half(node, index):
        """The projection whose interleaved heads ``node`` takes half ``index`` of, and the nodes between."""
        if node.op != "tensors.reshape" or source(node).op != "tensors.slice":
            return None
        part = source(node)
        split, attrs = source(part), part.attrs
        if (split.op != "tensors.reshape" or not _fp16_projection(source(split)) or len(_shape(split)) != 4
                or _shape(split)[2] != 2 or _shape(split)[0] < _MIN_TOKENS
                or (tuple(attrs["axes"]), tuple(attrs["starts"]), tuple(attrs["ends"])) != ((2,), (index,), (index + 1,))
                or len(uses[part.id]) != 1):
            return None
        tokens, heads, _, width = _shape(split)
        return (source(split), part, split) if _shape(node) == (tokens, heads, width) else None

    def query(pack):
        if pack.op != "tensors.pack" or pack.attrs["axis"] not in (-1, 2) or len(pack.attrs["lanes"]) != 1:
            return
        rope = source(pack)
        if not private(rope, "nn.rope") or not private(source(rope), "nn.norm_apply"):
            return
        apply = source(rope)
        value, stats, scale, bias = (nodes[name] for name in apply.inputs)
        found = half(value, 0)
        if (found is None or not private(stats, "nn.norm_stats") or stats.attrs["use_mean"] or source(stats) is not value
                or uses[value.id] != {apply.id, stats.id} or apply.attrs.get("round_before_scale")
                or apply.attrs["output_dtype"] != "float32" or bias.op != "builtin.splat_const" or bias.attrs["value"] != 0.0
                or rope.attrs["rotary_dim"] != 64 or len(_shape(scale)) != 1):
            return
        fused[pack.id] = make_node("nn.query_norm_rope_rows", pack.id, (found[0], scale, *(
            nodes[name] for name in rope.inputs[1:3])), {
            "heads": _shape(value)[1], "lanes": pack.attrs["lanes"][0], "epsilon": apply.attrs["epsilon"],
            "rotary_dim": rope.attrs["rotary_dim"]}, pack.metadata)

    def gated(cast):
        if (cast.op != "tensors.cast" or logical_type(cast.type).dtype != DType.FLOAT16 or has_ops(cast.attrs)
                or not all(_fp16_projection(nodes[name]) for name in uses[cast.id])):
            return
        flat = source(cast)
        if not private(flat, "tensors.reshape") or not private(source(flat), "math.mul"):
            return
        attention, gate = (nodes[name] for name in source(flat).inputs)
        if not private(attention, "tensors.unpack") or not private(gate, "math.sigmoid"):
            return
        found = half(source(gate), 1)
        if found is None or len(uses[gate.inputs[0]]) != 1 or source(attention).op != "nn.dsa_paged_attention":
            return
        fused[cast.id] = make_node("nn.gated_attention_rows", cast.id, (source(attention), found[0]), {}, cast.metadata)

    def gate_dot(gate):
        if gate.op != "math.sigmoid" or not private(source(gate), "math.reduce_sum") or has_ops(gate.attrs):
            return
        total = source(gate)
        if (tuple(total.attrs["axes"]) not in ((-1,), (1,)) or not total.attrs["keep_dims"]
                or not private(source(total), "math.mul")):
            return
        value, spread = (nodes[name] for name in source(total).inputs)
        if (not private(spread, "tensors.broadcast_to") or len(_shape(value)) != 2 or _shape(value)[0] < _MIN_TOKENS
                or _shape(value)[0] % GATE_DOT_TOKENS
                or _shape(source(spread)) not in ((1, _shape(value)[1]), (_shape(value)[1],))
                or not any(_fp16_projection(nodes[reader]) for name in uses[value.id] if nodes[name].op == "tensors.cast"
                           for reader in uses[name])):
            return
        fused[gate.id] = make_node("nn.gate_dot_rows", gate.id, (value, source(spread)), {}, gate.metadata)

    for node in module.nodes:
        query(node)
        gated(node)
        gate_dot(node)
    if not fused:
        return module
    result = replace(module, nodes=tuple(fused.get(node.id, node) for node in module.nodes))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))
