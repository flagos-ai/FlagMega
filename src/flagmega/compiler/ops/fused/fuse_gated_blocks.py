# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level IR matchers for SwiGLU, paired GLU, and gated residual fused regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import (
    _MAX_SINGLE_PASS_NORM_DIM,
    _build_region_node,
    _is_single_owner_float,
)
from flagmega.ir.core.model import DType, Node, TensorType, logical_type
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice


def _is_single_silu(body) -> bool:
    if isinstance(body, Fusion):
        return (
            len(body.nodes) == 2 and body.nodes[0].op == "builtin.var"
            and body.nodes[1].op == "math.silu" and body.nodes[1].inputs == (body.nodes[0].id,)
            and body.output == body.nodes[1].id
        )
    if isinstance(body, Mapping):
        nodes = body.get("nodes", ())
        return len(nodes) == 2 and nodes[1].get("op") == "math.silu"
    return False


def _quant_encoding_name(node: Node) -> str | None:
    enc = node.attrs.get("encoding")
    if isinstance(enc, Mapping):
        name = enc.get("name")
        return str(name).lower() if name else None
    return str(enc).lower() if isinstance(enc, str) and enc else None


def _unpack_silu_mul(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    """Return (gate_id, up_id, extra_retired) for silu(gate) * up (raw or pre_ops form)."""
    if node.op != "math.mul" or node.attrs.get("post_ops"):
        return None
    pre_ops = node.attrs.get("pre_ops") or {}
    if pre_ops:
        if len(pre_ops) != 1:
            return None
        if "lhs" in pre_ops and _is_single_silu(pre_ops["lhs"]):
            return node.inputs[0], node.inputs[1], ()
        if "rhs" in pre_ops and _is_single_silu(pre_ops["rhs"]):
            return node.inputs[1], node.inputs[0], ()
        return None
    lhs, rhs = node_map.get(node.inputs[0]), node_map.get(node.inputs[1])
    if (
        lhs is not None and lhs.op == "math.silu" and not has_ops(lhs.attrs)
        and uses[lhs.id] == 1 and lhs.id not in protected
    ):
        return lhs.inputs[0], node.inputs[1], (lhs.id,)
    if (
        rhs is not None and rhs.op == "math.silu" and not has_ops(rhs.attrs)
        and uses[rhs.id] == 1 and rhs.id not in protected
    ):
        return rhs.inputs[0], node.inputs[0], (rhs.id,)
    return None


def _last_axis_half_slice(slice_node: Node, source_type) -> tuple[int, int] | None:
    if slice_node.op != "tensors.slice" or has_ops(slice_node.attrs):
        return None
    src = logical_type(source_type)
    if not isinstance(src, TensorType) or src.rank != 2 or not src.shape[1].is_fixed:
        return None
    full_w = src.shape[1].fixed_value
    if full_w % 2 != 0:
        return None
    half = full_w // 2
    try:
        ranges = Slice.ranges(src, Slice.normalize_attrs(slice_node.attrs))
    except Exception:
        return None
    for axis, rng in ranges:
        if axis == 0:
            if not src.shape[0].is_fixed or rng != range(0, src.shape[0].fixed_value, 1):
                return None
        elif axis == 1:
            if rng.step != 1 or len(rng) != half or rng.start not in (0, half):
                return None
            return rng.start, half
        else:
            return None
    return None


def _swiglu_inputs(src, node_map, uses, protected):
    from flagmega.compiler.ops.fused.fuse_swiglu_scale import scaled_swiglu_inputs

    return scaled_swiglu_inputs(src, node_map, uses, protected) or ((src,), (), "swiglu")


@register_fusion_matcher(name="FuseSwiGLU", pattern="elementwise_chain", root_op="math.mul", order=60)
def _match_swiglu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type):
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    if gate_id == up_id or uses[gate_id] != 1 or uses[up_id] != 1 or gate_id in protected or up_id in protected:
        return None
    gate_s, up_s = node_map.get(gate_id), node_map.get(up_id)
    if gate_s is None or up_s is None or gate_s.inputs != up_s.inputs or len(gate_s.inputs) != 1:
        return None
    src = node_map.get(gate_s.inputs[0])
    if src is None or not _is_single_owner_float(src.type):
        return None
    g_info = _last_axis_half_slice(gate_s, src.type)
    u_info = _last_axis_half_slice(up_s, src.type)
    if g_info is None or u_info is None or g_info[0] == u_info[0]:
        return None
    silu_node = Node(f"{gate_s.id}_silu", "math.silu", (gate_s.id,), gate_s.type)
    mul_node = Node(node.id, "math.mul", (silu_node.id, up_s.id), node.type)
    inputs, scale_nodes, kind = _swiglu_inputs(src, node_map, uses, protected)
    fused = _build_region_node(
        node.id, inputs,
        tuple(replace(item, metadata={}) for item in (*scale_nodes, gate_s, up_s)) + (silu_node, mul_node),
        (mul_node.id,),
        pattern="elementwise_chain",
        schedule_hint={"fusion_kind": kind, "gate_first": g_info[0] == 0},
        metadata=node.metadata,
    )
    dead = (*(item.id for item in scale_nodes), gate_s.id, up_s.id, *extra)
    return fused, dead, (*scale_nodes, gate_s, up_s, node), "elementwise_chain", kind


@register_fusion_matcher(name="FusePairedGLU", pattern="matmul_epilogue", root_op="math.mul", order=70)
def _match_paired_glu(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if not _is_single_owner_float(node.type) or logical_type(node.type).dtype != DType.BFLOAT16:
        return None
    unpacked = _unpack_silu_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    gate_id, up_id, extra = unpacked
    if gate_id == up_id or uses[gate_id] != 1 or uses[up_id] != 1 or gate_id in protected or up_id in protected:
        return None
    gate, up = node_map.get(gate_id), node_map.get(up_id)
    if (
        gate is None or up is None or gate.op != "math.matmul" or up.op != "math.matmul"
        or has_ops(gate.attrs) or has_ops(up.attrs)
        or not gate.attrs.get("transpose_b") or not up.attrs.get("transpose_b")
        or gate.inputs[0] != up.inputs[0] or logical_type(gate.type) != logical_type(up.type)
    ):
        return None
    x, wg, wu = node_map.get(gate.inputs[0]), node_map.get(gate.inputs[1]), node_map.get(up.inputs[1])
    if (
        x is None or wg is None or wu is None
        or wg.op != "tensors.quantize" or wu.op != "tensors.quantize"
        or _quant_encoding_name(wg) != "iq4_xs" or _quant_encoding_name(wu) != "iq4_xs"
        or len({x.id, wg.id, wu.id}) != 3
    ):
        return None
    x_t = logical_type(x.type)
    if (
        not isinstance(x_t, TensorType) or x_t.rank != 2
        or not x_t.shape[1].is_fixed or x_t.shape[1].fixed_value % 512 != 0
    ):
        return None
    silu_node = Node(f"{gate.id}_silu", "math.silu", (gate.id,), gate.type)
    mul_node = Node(node.id, "math.mul", (silu_node.id, up.id), node.type)
    fused = _build_region_node(
        node.id, (x, wg, wu),
        (replace(gate, metadata={}), replace(up, metadata={}), silu_node, mul_node),
        (mul_node.id,),
        pattern="matmul_epilogue",
        schedule_hint={"fusion_kind": "paired_glu", "activation": "silu", "weight_encoding": "iq4_xs"},
        metadata=gate.metadata,
    )
    return fused, (gate.id, up.id, *extra), (gate, up, node), "matmul_epilogue", "paired_glu"


def _match_gated_add_parts(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "math.add" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    out_t = logical_type(node.type)
    if out_t.rank != 2 or not out_t.shape[1].is_fixed:
        return None
    for res_idx, mul_idx in ((0, 1), (1, 0)):
        mul, res = node_map.get(node.inputs[mul_idx]), node_map.get(node.inputs[res_idx])
        if (
            mul is None or res is None or mul.op != "math.mul" or has_ops(mul.attrs)
            or uses[mul.id] != 1 or mul.id in protected or logical_type(res.type) != out_t
        ):
            continue
        for br_idx, gate_idx in ((0, 1), (1, 0)):
            branch, gate_in = node_map.get(mul.inputs[br_idx]), node_map.get(mul.inputs[gate_idx])
            if branch is None or gate_in is None or logical_type(branch.type) != out_t:
                continue
            retired, bcast_nodes, gate = [mul.id], [], gate_in
            if (
                gate_in.op == "tensors.broadcast_to" and not has_ops(gate_in.attrs)
                and uses[gate_in.id] == 1 and gate_in.id not in protected
            ):
                gate = node_map.get(gate_in.inputs[0])
                if gate is None:
                    continue
                retired.append(gate_in.id)
                bcast_nodes.append(replace(gate_in, metadata={}))
            gate_t = logical_type(gate.type)
            if gate_t.dtype == out_t.dtype and (
                (gate_t.rank == 2 and gate_t.shape[0].value == 1 and gate_t.shape[1] == out_t.shape[1])
                or (gate_t.rank == 1 and gate_t.shape[0] == out_t.shape[1])
            ):
                if len({res.id, branch.id, gate.id}) != 3:
                    continue
                return res, branch, gate, mul, tuple(bcast_nodes), tuple(retired)
    return None


def _match_sigmoid_scale_post_ops(post) -> float | None:
    """Match post_ops representing sigmoid followed by math.scale."""
    if not post:
        return None
    if len(post) == 1 and isinstance(post[0], Fusion):
        ns = post[0].nodes
        if (
            len(ns) == 3 and ns[0].op == "builtin.var"
            and ns[1].op == "math.sigmoid" and ns[1].inputs == (ns[0].id,)
            and ns[2].op == "math.scale" and ns[2].inputs == (ns[1].id,)
            and post[0].output == ns[2].id
        ):
            return float(ns[2].attrs["scale"])
    if len(post) == 2 and all(isinstance(p, Fusion) and len(p.nodes) == 2 for p in post):
        s_op, sc_op = post[0].nodes[1], post[1].nodes[1]
        if s_op.op == "math.sigmoid" and sc_op.op == "math.scale":
            return float(sc_op.attrs["scale"])
    return None


def _unpack_outer_gate_slice(
    gate: Node, streams: int, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    """Peel optional scale(sigmoid(scale(slice(raw, off:off+streams), s1)), s2)."""
    if uses[gate.id] != 1 or gate.id in protected:
        return gate, (), (), {}
    body: list[Node] = []
    dead: list[str] = []
    cur: Node | None = gate
    in_scale: float | None = None
    out_scale: float | None = None
    if cur.op == "math.scale" and not cur.attrs.get("pre_ops"):
        post = cur.attrs.get("post_ops") or ()
        if post and (os_val := _match_sigmoid_scale_post_ops(post)) is not None:
            in_scale = float(cur.attrs["scale"])
            out_scale = os_val
            s1_id, sig_id = f"{cur.id}_s1", f"{cur.id}_sig"
            body.append(Node(cur.id, "math.scale", (sig_id,), cur.type, attrs={"scale": out_scale}))
            body.append(Node(sig_id, "math.sigmoid", (s1_id,), cur.type))
            body.append(Node(s1_id, "math.scale", cur.inputs, cur.type, attrs={"scale": in_scale}))
            dead.append(cur.id)
            cur = node_map.get(cur.inputs[0])
        elif not post:
            out_scale = float(cur.attrs["scale"])
            sig = node_map.get(cur.inputs[0])
            if (
                sig is not None and sig.op == "math.sigmoid" and not has_ops(sig.attrs)
                and uses[sig.id] == 1 and sig.id not in protected
            ):
                sc1 = node_map.get(sig.inputs[0])
                if (
                    sc1 is not None and sc1.op == "math.scale" and not has_ops(sc1.attrs)
                    and uses[sc1.id] == 1 and sc1.id not in protected
                ):
                    in_scale = float(sc1.attrs["scale"])
                    body.extend((replace(cur, metadata={}), replace(sig, metadata={}), replace(sc1, metadata={})))
                    dead.extend((cur.id, sig.id, sc1.id))
                    cur = node_map.get(sc1.inputs[0])
    if cur is None or in_scale is None or out_scale is None:
        return gate, (), (), {}
    if (
        cur.op != "tensors.slice" or has_ops(cur.attrs)
        or uses[cur.id] != 1 or cur.id in protected
    ):
        return gate, (), (), {}
    raw = node_map.get(cur.inputs[0])
    if raw is None:
        return gate, (), (), {}
    raw_t = logical_type(raw.type)
    if not (isinstance(raw_t, TensorType) and raw_t.rank == 2 and raw_t.shape[1].is_fixed):
        return gate, (), (), {}
    ranges = Slice.ranges(raw_t, cur.attrs)
    if len(ranges) != 1 or ranges[0][0] != 1:
        return gate, (), (), {}
    sl = ranges[0][1]
    if sl.step != 1 or sl.stop - sl.start != streams:
        return gate, (), (), {}
    body.append(replace(cur, metadata={}))
    dead.append(cur.id)
    hint = {
        "gate_col_offset": int(sl.start),
        "gate_in_scale": in_scale,
        "gate_out_scale": out_scale,
    }
    return raw, tuple(reversed(body)), tuple(dead), hint


def _match_outer_gated_add_parts(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str], *, peel_gate: bool = True,
):
    """Match res[T, C*H] + reshape(bcast(reshape(branch[T, H])) * bcast(reshape(gate[T, C])), [T, C*H])."""
    if node.op != "math.add" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
        return None
    out_t = logical_type(node.type)
    if out_t.rank != 2 or not out_t.shape[1].is_fixed:
        return None
    full_w = out_t.shape[1].fixed_value
    for res_idx, delta_idx in ((0, 1), (1, 0)):
        res, delta = node_map.get(node.inputs[res_idx]), node_map.get(node.inputs[delta_idx])
        if (
            res is None or delta is None or delta.op != "tensors.reshape" or has_ops(delta.attrs)
            or uses[delta.id] != 1 or delta.id in protected or logical_type(res.type) != out_t
        ):
            continue
        mul = node_map.get(delta.inputs[0])
        if (
            mul is None or mul.op != "math.mul" or has_ops(mul.attrs)
            or uses[mul.id] != 1 or mul.id in protected
        ):
            continue
        mul_t = logical_type(mul.type)
        if (
            not isinstance(mul_t, TensorType) or mul_t.rank != 3 or mul_t.dtype != out_t.dtype
            or mul_t.shape[0] != out_t.shape[0]
            or not mul_t.shape[1].is_fixed or not mul_t.shape[2].is_fixed
        ):
            continue
        streams, hidden = mul_t.shape[1].fixed_value, mul_t.shape[2].fixed_value
        if streams * hidden != full_w:
            continue
        b0, b1 = node_map.get(mul.inputs[0]), node_map.get(mul.inputs[1])
        if (
            b0 is None or b1 is None or b0.op != "tensors.broadcast_to" or b1.op != "tensors.broadcast_to"
            or has_ops(b0.attrs) or has_ops(b1.attrs)
            or uses[b0.id] != 1 or uses[b1.id] != 1 or b0.id in protected or b1.id in protected
        ):
            continue
        for b_br, b_g in ((b0, b1), (b1, b0)):
            r_br, r_g = node_map.get(b_br.inputs[0]), node_map.get(b_g.inputs[0])
            if (
                r_br is None or r_g is None or r_br.op != "tensors.reshape" or r_g.op != "tensors.reshape"
                or has_ops(r_br.attrs) or has_ops(r_g.attrs)
                or uses[r_br.id] != 1 or uses[r_g.id] != 1 or r_br.id in protected or r_g.id in protected
            ):
                continue
            r_br_t, r_g_t = logical_type(r_br.type), logical_type(r_g.type)
            if (
                r_br_t.rank != 3 or r_br_t.shape[0] != out_t.shape[0]
                or r_br_t.shape[1].value != 1 or r_br_t.shape[2].value != hidden
                or r_g_t.rank != 3 or r_g_t.shape[0] != out_t.shape[0]
                or r_g_t.shape[1].value != streams or r_g_t.shape[2].value != 1
            ):
                continue
            branch, gate = node_map.get(r_br.inputs[0]), node_map.get(r_g.inputs[0])
            if branch is None or gate is None:
                continue
            br_t, g_t = logical_type(branch.type), logical_type(gate.type)
            if (
                br_t.dtype != out_t.dtype or g_t.dtype != out_t.dtype
                or br_t.rank != 2 or br_t.shape[0] != out_t.shape[0] or br_t.shape[1].value != hidden
                or g_t.rank != 2 or g_t.shape[0] != out_t.shape[0] or g_t.shape[1].value != streams
                or len({res.id, branch.id, gate.id}) != 3
            ):
                continue
            if peel_gate:
                raw_gate, gate_body, gate_dead, gate_hint = _unpack_outer_gate_slice(
                    gate, streams, node_map, uses, protected,
                )
            else:
                raw_gate, gate_body, gate_dead, gate_hint = gate, (), (), {}
            if len({res.id, branch.id, raw_gate.id}) != 3:
                continue
            body = (
                *gate_body,
                replace(r_br, metadata={}),
                replace(b_br, metadata={}),
                replace(r_g, metadata={}),
                replace(b_g, metadata={}),
                replace(mul, metadata={}),
                replace(delta, metadata={}),
            )
            retired = (*gate_dead, r_br.id, b_br.id, r_g.id, b_g.id, mul.id, delta.id)
            chain = (*(node_map[nid] for nid in gate_dead if nid in node_map), b_br, b_g, mul, node)
            return res, branch, raw_gate, streams, hidden, body, retired, chain, gate_hint
    return None


@register_fusion_matcher(name="FuseGatedResidualAdd", pattern="elementwise_chain", root_op="math.add", order=80)
def _match_gated_residual_add(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    parts = _match_gated_add_parts(node, node_map, uses, protected)
    if parts is not None:
        res, branch, gate, mul, bcast_nodes, retired = parts
        out_node = replace(node, metadata={})
        fused = _build_region_node(
            node.id, (res, branch, gate),
            (*bcast_nodes, replace(mul, metadata={}), out_node),
            (out_node.id,),
            pattern="elementwise_chain",
            schedule_hint={"fusion_kind": "gated_residual_add"},
            metadata=node.metadata,
        )
        return fused, retired, (*bcast_nodes, mul, node), "elementwise_chain", "gated_residual_add"
    outer = _match_outer_gated_add_parts(node, node_map, uses, protected)
    if outer is None:
        return None
    res, branch, gate, streams, hidden, body, retired, chain, gate_hint = outer
    out_node = replace(node, metadata={})
    fused = _build_region_node(
        node.id, (res, branch, gate),
        (*body, out_node),
        (out_node.id,),
        pattern="elementwise_chain",
        schedule_hint={
            "fusion_kind": "gated_residual_add",
            "outer_mode": True,
            "streams": streams,
            "hidden": hidden,
            **gate_hint,
        },
        metadata=node.metadata,
    )
    return fused, retired, chain, "elementwise_chain", "gated_residual_add"


@register_fusion_matcher(
    name="FuseGatedResidualNorm", pattern="residual_norm", egraph=False, multi_output=True, order=10,
)
def _match_gated_residual_norm(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if (
        node.op != "nn.layer_norm" or node.attrs.get("variance_mode") is not None
        or has_ops(node.attrs) or not _is_single_owner_float(node.type)
    ):
        return None
    ln_t = logical_type(node.type)
    if ln_t.rank != 2 or not ln_t.shape[1].is_fixed or ln_t.shape[1].fixed_value > _MAX_SINGLE_PASS_NORM_DIM:
        return None
    add = node_map.get(node.inputs[0])
    if add is None or add.id in protected:
        return None
    parts = _match_gated_add_parts(add, node_map, uses, protected)
    if parts is None:
        return None
    res, branch, gate, mul, bcast_nodes, add_retired = parts
    scale, bias = node_map[node.inputs[1]], node_map[node.inputs[2]]
    if len({res.id, branch.id, gate.id, scale.id, bias.id}) != 5:
        return None
    add_body, ln_body = replace(add, metadata={}), replace(node, metadata={})
    fused_id = f"{node.id}_fused"
    while fused_id in node_map:
        fused_id += "_"
    fused = _build_region_node(
        fused_id, (res, branch, gate, scale, bias),
        (*bcast_nodes, replace(mul, metadata={}), add_body, ln_body),
        (add_body.id, ln_body.id),
        pattern="residual_norm",
        schedule_hint={
            "fusion_kind": "gated_residual_norm",
            "epsilon": float(node.attrs.get("epsilon", 1e-6)),
            "use_mean": bool(node.attrs.get("use_mean", True)),
            "round_before_scale": bool(node.attrs.get("round_before_scale", False)),
        },
        metadata=node.metadata,
    )
    get_res = Node(add.id, "builtin.get_item", (fused.id,), add.type, attrs={"index": 0})
    get_norm = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 1})
    return (
        (fused, get_res, get_norm),
        (add.id, *add_retired),
        (*bcast_nodes, mul, add, node),
        "residual_norm",
        "gated_residual_norm",
    )
