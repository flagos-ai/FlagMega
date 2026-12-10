# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse the one-to-six-token GDN state update with its sole Q8_1 preparation."""

from collections import defaultdict
from dataclasses import replace

from flagmega.codegen.triton.candidates.gdn_sm120 import matches_recurrent_attrs
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.nn.gdn_fused_q8 import CONV_ATTRS, RECURRENT_ATTRS, GdnFusedQ8
from flagmega.rules.neutral._utility import make_node


def _item(node, index):
    return node.op == "builtin.get_item" and node.attrs.get("index") == index


def fuse_sm120_gdn_q8(module):
    nodes = module.node_map
    users = defaultdict(list)
    for node in module.nodes:
        for source in node.inputs:
            users[source].append(node)
    for function in module.functions:
        for value in (*function.parameters, *function.outputs):
            users[value].append(None)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    replacements, removed = {}, set()
    defaults = GdnFusedQ8.normalize_attrs({})

    for q8 in module.nodes:
        if q8.op != "math.q8_1_prepare" or any(q8.attrs.get(name) != value for name, value in (
            ("logical_k", 6144), ("padded_k", 6144), ("group_count", 192), ("source_dtype", "bfloat16"),
        )):
            continue
        gated = nodes[q8.inputs[0]]
        if not _item(gated, 0) or users[gated.id] != [q8]:
            continue
        recurrent = nodes[gated.inputs[0]]
        if (recurrent.op != "nn.gdn_recurrent_core" or not matches_recurrent_attrs(recurrent.attrs)
                or recurrent.attrs.get("round_normalized_qk", False)):
            continue
        other = [user for user in users[recurrent.id] if user != gated]
        if other and (len(other) != 1 or other[0] is None or not _item(other[0], 1)):
            continue
        rec_state_in, convolved, *operands = (nodes[source] for source in recurrent.inputs)
        if not _item(convolved, 0) or users[convolved.id] != [recurrent]:
            continue
        conv = nodes[convolved.inputs[0]]
        if conv.op != "nn.gdn_convolution" or conv.attrs.get("conv_kernel_size") != 4:
            continue
        qkv, state, weight, *state_out = (nodes[source] for source in conv.inputs)
        dead = {conv.id, convolved.id, recurrent.id, gated.id}
        if state_out:
            if operands[-1:] != state_out or rec_state_in != state or users[conv.id] != [convolved]:
                continue
            operands = operands[:-1]
        else:
            if (len(operands) != 7 or not _item(rec_state_in, 1) or rec_state_in.inputs != convolved.inputs
                    or users[rec_state_in.id] != [recurrent] or len(users[conv.id]) != 2):
                continue
            dead.add(rec_state_in.id)
        if any(not node.effect.is_pure for node in module.nodes[positions[conv.id] + 1:positions[q8.id]]
               if node.id not in dead):
            continue
        attrs = {name: conv.attrs.get(name, defaults[name]) for name in CONV_ATTRS}
        attrs.update((name, recurrent.attrs.get(name, "grouped" if name == "value_head_order" else defaults[name]))
                     for name in RECURRENT_ATTRS)
        try:
            fused = make_node("nn.gdn_fused_q8", recurrent.id + ".fused_q8",
                              (state, qkv, weight, *operands, *state_out), attrs, recurrent.metadata)
        except IRSchemaError:
            continue
        if fused.type.fields[0] != q8.type:
            continue
        replacements[recurrent.id] = fused
        replacements[q8.id] = make_node("builtin.get_item", q8.id, (fused,), {"index": 0}, q8.metadata)
        if other:
            rec_state, = other
            replacements[rec_state.id] = make_node("builtin.get_item", rec_state.id, (fused,),
                                                   {"index": 1}, rec_state.metadata)
        removed.update(dead - {recurrent.id})

    if not replacements:
        return module
    return replace(module, nodes=tuple(replacements.get(node.id, node)
                                       for node in module.nodes if node.id not in removed))
