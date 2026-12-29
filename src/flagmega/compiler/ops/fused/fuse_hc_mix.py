# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse adjacent HC8 norm+down and up+collapse regions to elide the 4-stream Norm buffer."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import Node, TupleType
from flagmega.ir.core.region import InlineRegion, Region


def _merge_region_bodies(
    nd_node: Node,
    up_node: Node,
    down_out_idx: int,
    norm_out_idx: int,
    has_residual: bool,
) -> tuple[InlineRegion, tuple[str, ...]]:
    """Inline hc_norm_down and hc_up_collapse bodies into one verifiable InlineRegion."""
    nd_body: InlineRegion = nd_node.attrs["region"]
    up_body: InlineRegion = up_node.attrs["region"]
    nd_params = list(nd_body.region.parameters)
    up_params = list(up_body.region.parameters)
    # up_node inputs are (raw_head, norm, up_weight); bind raw_head & norm to nd outputs.
    up_w_var = f"{up_params[2]}_upw"
    prefix_nd = {nid: f"nd_{nid}" for nid in (n.id for n in nd_body.nodes) if nid not in nd_params}
    prefix_up = {nid: f"up_{nid}" for nid in (n.id for n in up_body.nodes) if nid not in up_params}

    nd_nodes = []
    for n in nd_body.nodes:
        if n.op == "builtin.var":
            nd_nodes.append(n)
            continue
        nd_nodes.append(replace(
            n, id=prefix_nd[n.id], inputs=tuple(prefix_nd.get(i, i) for i in n.inputs),
        ))
    down_id = prefix_nd.get(nd_body.region.outputs[down_out_idx], nd_body.region.outputs[down_out_idx])
    norm_id = prefix_nd.get(nd_body.region.outputs[norm_out_idx], nd_body.region.outputs[norm_out_idx])
    upd_id = (
        prefix_nd.get(nd_body.region.outputs[0], nd_body.region.outputs[0]) if has_residual else None
    )

    up_var_node = next(n for n in up_body.nodes if n.id == up_params[2])
    up_rebind = {up_params[0]: down_id, up_params[1]: norm_id, up_params[2]: up_w_var}
    up_nodes = [replace(up_var_node, id=up_w_var, attrs={**up_var_node.attrs, "name": up_w_var})]
    for n in up_body.nodes:
        if n.op == "builtin.var":
            continue
        up_nodes.append(replace(
            n,
            id=prefix_up[n.id],
            inputs=tuple(up_rebind.get(i, prefix_up.get(i, i)) for i in n.inputs),
        ))

    up_outs = tuple(prefix_up.get(o, up_rebind.get(o, o)) for o in up_body.region.outputs)
    all_outs = (*up_outs, upd_id) if upd_id is not None else up_outs
    params = (*nd_params, up_w_var)
    body = InlineRegion(
        Region(nd_body.region.name, params, all_outs, dict(nd_body.region.attrs)),
        tuple((*nd_nodes, *up_nodes)),
    )
    return body, all_outs


@register_fusion_matcher(
    name="FuseHcMix",
    pattern="residual_stream_mix",
    root_op="builtin.fused_region",
    egraph=False,
    multi_output=True,
    order=13,
)
def _match_hc_mix(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if node.op != "builtin.fused_region" or node.id in protected:
        return None
    up_hint = node.attrs.get("schedule_hint")
    if not isinstance(up_hint, Mapping) or up_hint.get("fusion_kind") != "hc_up_collapse":
        return None
    if len(node.inputs) != 3:
        return None
    raw_head = node_map.get(node.inputs[0])
    norm = node_map.get(node.inputs[1])
    up_w = node_map.get(node.inputs[2])
    if (
        raw_head is None or norm is None or up_w is None
        or raw_head.op != "builtin.get_item" or norm.op != "builtin.get_item"
        or uses[raw_head.id] != 1 or uses[norm.id] != 1
        or raw_head.id in protected or norm.id in protected
        or raw_head.inputs != norm.inputs
    ):
        return None
    hc_nd = node_map.get(raw_head.inputs[0])
    if hc_nd is None or hc_nd.op != "builtin.fused_region" or hc_nd.id in protected:
        return None
    nd_hint = hc_nd.attrs.get("schedule_hint")
    if not isinstance(nd_hint, Mapping) or nd_hint.get("fusion_kind") != "hc_norm_down":
        return None
    if nd_hint.get("has_up_collapse"):
        return None
    has_res = bool(nd_hint.get("has_residual", False))
    norm_idx = 1 if has_res else 0
    down_idx = 2 if has_res else 1
    if int(norm.attrs.get("index", -1)) != norm_idx or int(raw_head.attrs.get("index", -1)) != down_idx:
        return None

    get_upd: Node | None = None
    if has_res:
        if uses[hc_nd.id] != 3:
            return None
        get_upd = next(
            (
                n for n in node_map.values()
                if n.op == "builtin.get_item" and n.inputs == (hc_nd.id,) and int(n.attrs.get("index", -1)) == 0
            ),
            None,
        )
        if get_upd is None or get_upd.id in protected:
            return None
    elif uses[hc_nd.id] != 2:
        return None

    outer_inputs = (*hc_nd.inputs, up_w.id)
    if len(set(outer_inputs)) != len(outer_inputs):
        return None

    body, _ = _merge_region_bodies(hc_nd, node, down_idx, norm_idx, has_res)
    merged_hint = {
        **nd_hint,
        "has_up_collapse": True,
        "rank": int(up_hint["rank"]),
        "stream_scale": float(up_hint["stream_scale"]),
        "head_scale": float(up_hint.get("head_scale", 1.0)),
        "head_silu": bool(up_hint.get("head_silu", False)),
        "has_injection": bool(up_hint.get("has_injection", False)),
        "inj_in_scale": float(up_hint.get("inj_in_scale", 0.25)),
        "inj_out_scale": float(up_hint.get("inj_out_scale", 2.0)),
        "has_tap": bool(up_hint.get("has_tap", False)),
    }
    attrs = {"pattern": "residual_stream_mix", "region": body, "schedule_hint": merged_hint}

    outer_input_nodes = tuple(node_map[i] for i in outer_inputs)
    if isinstance(node.type, TupleType):
        fused = make_node(
            node.id, "builtin.fused_region", outer_input_nodes, attrs=attrs, metadata=dict(node.metadata),
        )
        dead = (hc_nd.id, norm.id, raw_head.id, *((get_upd.id,) if get_upd is not None else ()))
        if get_upd is not None:
            upd_get = Node(
                get_upd.id, "builtin.get_item", (fused.id,), get_upd.type,
                attrs={"index": len(node.type.fields)}, metadata=get_upd.metadata,
            )
            emitted: tuple[Node, ...] = (fused, upd_get)
        else:
            emitted = (fused,)
        return emitted, dead, (hc_nd, node), "residual_stream_mix", "hc_norm_down"

    if get_upd is None:
        fused = make_node(
            node.id, "builtin.fused_region", outer_input_nodes, attrs=attrs, metadata=dict(node.metadata),
        )
        return (fused,), (hc_nd.id, norm.id, raw_head.id), (hc_nd, node), "residual_stream_mix", "hc_norm_down"

    fused_id = f"{node.id}_hc_mix"
    while fused_id in node_map:
        fused_id += "_"
    fused = make_node(
        fused_id, "builtin.fused_region", outer_input_nodes, attrs=attrs, metadata=dict(node.metadata),
    )
    get_mix = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 0}, metadata=node.metadata)
    new_upd = Node(
        get_upd.id, "builtin.get_item", (fused.id,), get_upd.type, attrs={"index": 1}, metadata=get_upd.metadata,
    )
    dead_all = (hc_nd.id, norm.id, raw_head.id, get_upd.id)
    return (fused, get_mix, new_upd), dead_all, (hc_nd, node), "residual_stream_mix", "hc_norm_down"
