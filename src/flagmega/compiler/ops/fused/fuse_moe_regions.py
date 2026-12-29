# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class high-level IR matcher for indirect-bank routed NVFP4 MoE MLP regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir.core.model import Node, QuantizedTensorType, logical_type
from flagmega.ir.fusion.op_fusion import has_ops


def _is_nvfp4_bank_wait(node: Node | None, component: int) -> bool:
    return (
        node is not None
        and node.op == "mem.bank_wait"
        and int(node.attrs.get("component", -1)) == component
        and isinstance(node.type, QuantizedTensorType)
        and node.type.encoding.name == "nvfp4"
    )


@register_fusion_matcher(name="FuseRoutedMoeMlp", pattern="routed_moe_mlp", root_op="nn.moe_combine", order=15)
def _match_routed_moe_mlp(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if node.op != "nn.moe_combine" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    if len(node.inputs) != 2:
        return None
    down = node_map.get(node.inputs[0])
    scores = node_map.get(node.inputs[1])
    if (
        down is None or scores is None or down.op != "nn.grouped_matmul" or has_ops(down.attrs)
        or uses[down.id] != 1 or down.id in protected or len(down.inputs) != 3
    ):
        return None
    act = node_map.get(down.inputs[0])
    w_down = node_map.get(down.inputs[1])
    indices = node_map.get(down.inputs[2])
    if (
        act is None or indices is None or not _is_nvfp4_bank_wait(w_down, 2)
        or act.op != "math.mul" or has_ops(act.attrs)
        or uses[act.id] != 1 or act.id in protected or len(act.inputs) != 2
    ):
        return None
    silu, up = None, None
    for si, ui in ((0, 1), (1, 0)):
        cand_s, cand_u = node_map.get(act.inputs[si]), node_map.get(act.inputs[ui])
        if (
            cand_s is not None and cand_u is not None
            and cand_s.op == "math.silu" and not has_ops(cand_s.attrs)
            and uses[cand_s.id] == 1 and cand_s.id not in protected
            and cand_u.op == "nn.grouped_matmul" and not has_ops(cand_u.attrs)
            and uses[cand_u.id] == 1 and cand_u.id not in protected
        ):
            silu, up = cand_s, cand_u
            break
    if silu is None or up is None or len(up.inputs) != 3:
        return None
    gate = node_map.get(silu.inputs[0])
    if (
        gate is None or gate.op != "nn.grouped_matmul" or has_ops(gate.attrs)
        or uses[gate.id] != 1 or gate.id in protected or len(gate.inputs) != 3
    ):
        return None
    x = node_map.get(gate.inputs[0])
    w_gate = node_map.get(gate.inputs[1])
    w_up = node_map.get(up.inputs[1])
    if (
        x is None or up.inputs[0] != x.id
        or gate.inputs[2] != indices.id or up.inputs[2] != indices.id
        or not _is_nvfp4_bank_wait(w_gate, 0) or not _is_nvfp4_bank_wait(w_up, 1)
    ):
        return None
    bank_id = str(w_gate.attrs["bank_id"])
    if str(w_up.attrs["bank_id"]) != bank_id or str(w_down.attrs["bank_id"]) != bank_id:
        return None
    if w_gate.inputs[:4] != w_up.inputs[:4] or w_gate.inputs[:4] != w_down.inputs[:4]:
        return None
    k_dim = logical_type(x.type).shape[-1].fixed_value
    i_dim = logical_type(gate.type).shape[-1].fixed_value
    top_k = logical_type(indices.type).shape[1].fixed_value
    experts = int(w_gate.attrs["logical_shape"][0])
    if k_dim is None or i_dim is None or top_k is None or i_dim != 512 or k_dim % 256 != 0:
        return None
    outer_inputs = (x, indices, scores, w_gate, w_up, w_down)
    if len({n.id for n in outer_inputs}) != 6:
        return None
    body_nodes = tuple(replace(n, metadata={}) for n in (gate, up, silu, act, down, node))
    fused = _build_region_node(
        node.id,
        outer_inputs,
        body_nodes,
        (node.id,),
        pattern="routed_moe_mlp",
        schedule_hint={
            "fusion_kind": "routed_nvfp4_mlp",
            "bank_id": bank_id,
            "experts": experts,
            "top_k": top_k,
            "intermediate_size": i_dim,
            "hidden_size": k_dim,
        },
        metadata=node.metadata,
    )
    dead = (gate.id, up.id, silu.id, act.id, down.id)
    chain = (gate, up, silu, act, down, node)
    return fused, dead, chain, "routed_moe_mlp", "routed_nvfp4_mlp"
