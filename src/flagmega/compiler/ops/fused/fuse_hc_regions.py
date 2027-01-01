# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""First-class high-level IR matcher for Hyper-Connections stream-collapse regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.ir.core.model import DType, Node, TensorType, logical_type
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice


def _unpack_head_silu_scale_slice(
    head: Node, rank: int, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    """Peel optional silu(scale(slice(raw, 0:rank))) feeding HC8 up_proj."""
    if uses[head.id] != 1 or head.id in protected:
        return head, 1.0, False, (), ()
    body: list[Node] = []
    dead: list[str] = []
    cur = head
    head_silu = False
    head_scale = 1.0
    if cur.op == "math.silu" and not has_ops(cur.attrs):
        head_silu = True
        body.append(replace(cur, metadata={}))
        dead.append(cur.id)
        nxt = node_map.get(cur.inputs[0])
        if nxt is None or uses[nxt.id] != 1 or nxt.id in protected:
            return head, 1.0, False, (), ()
        cur = nxt
    if cur.op == "math.scale" and not cur.attrs.get("pre_ops"):
        post = cur.attrs.get("post_ops") or ()
        if not head_silu and len(post) == 1 and _is_single_unary(post[0], "math.silu") is not None:
            head_silu = True
            head_scale = float(cur.attrs["scale"])
            scale_id = f"{cur.id}_scale"
            body.append(Node(cur.id, "math.silu", (scale_id,), cur.type))
            body.append(Node(scale_id, "math.scale", cur.inputs, cur.type, attrs={"scale": head_scale}))
            dead.append(cur.id)
            cur = node_map.get(cur.inputs[0])
        elif not post:
            head_scale = float(cur.attrs["scale"])
            body.append(replace(cur, metadata={}))
            dead.append(cur.id)
            cur = node_map.get(cur.inputs[0])
        else:
            return head, 1.0, False, (), ()
    if cur is None or (head_scale == 1.0 and not head_silu):
        return head, 1.0, False, (), ()
    if (
        cur.op == "tensors.slice" and not has_ops(cur.attrs)
        and uses[cur.id] == 1 and cur.id not in protected
    ):
        raw = node_map.get(cur.inputs[0])
        if raw is not None:
            raw_t = logical_type(raw.type)
            if isinstance(raw_t, TensorType) and raw_t.rank == 2 and raw_t.shape[1].is_fixed:
                ranges = Slice.ranges(raw_t, cur.attrs)
                if len(ranges) == 1 and ranges[0][0] == 1:
                    sl = ranges[0][1]
                    if sl.start == 0 and sl.step == 1 and sl.stop == rank:
                        body.append(replace(cur, metadata={}))
                        dead.append(cur.id)
                        cur = raw
    return cur, head_scale, head_silu, tuple(reversed(body)), tuple(dead)


def _is_single_unary(body, op_name: str) -> Node | None:
    if (
        isinstance(body, Fusion)
        and len(body.nodes) == 2
        and body.nodes[0].op == "builtin.var"
        and body.nodes[1].op == op_name
        and body.nodes[1].inputs == (body.nodes[0].id,)
        and body.output == body.nodes[1].id
    ):
        return body.nodes[1]
    return None


def _is_q8_block32_weight(weight: Node | None, node_map: Mapping[str, Node]) -> bool:
    if weight is None or weight.op != "tensors.quantize" or len(weight.inputs) < 2:
        return False
    if weight.attrs.get("scale_block") != (1, 32):
        return False
    enc = str(weight.attrs.get("native_encoding", "")).lower()
    if enc not in ("q8_0", "block_fp8", ""):
        return False
    codes = node_map.get(weight.inputs[0])
    if codes is None:
        return False
    return logical_type(codes.type).dtype == DType.UINT8


def _unpack_scale_reduce(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    """Unpack optional outer cast + math.scale + math.reduce_sum(axis=1)."""
    dead: list[str] = []
    outer_cast: Node | None = None
    cur = node
    if cur.op == "tensors.cast" and not has_ops(cur.attrs):
        inner = node_map.get(cur.inputs[0])
        if inner is None or uses[inner.id] != 1 or inner.id in protected:
            return None
        outer_cast = cur
        dead.append(inner.id)
        cur = inner
    if cur.op == "math.scale" and not has_ops(cur.attrs):
        stream_scale = float(cur.attrs["scale"])
        red = node_map.get(cur.inputs[0])
        if red is None or red.op != "math.reduce_sum" or has_ops(red.attrs):
            return None
        if uses[red.id] != 1 or red.id in protected:
            return None
        dead.append(red.id)
        return red, cur, outer_cast, stream_scale, dead
    if cur.op == "math.reduce_sum" and not cur.attrs.get("pre_ops"):
        post = cur.attrs.get("post_ops") or ()
        if len(post) != 1:
            return None
        scale_op = _is_single_unary(post[0], "math.scale")
        if scale_op is None:
            return None
        stream_scale = float(scale_op.attrs["scale"])
        return cur, None, outer_cast, stream_scale, dead
    return None


def _unpack_norm_mul_gate(mul, node_map, uses, protected, *, require_dense_projection: bool = True):
    """Match norm * reshape(sigmoid(up_proj)) in raw or pre_ops form."""
    if mul.op != "math.mul" or mul.attrs.get("post_ops") or len(mul.inputs) != 2:
        return None
    pre_ops = mul.attrs.get("pre_ops") or {}
    if len(pre_ops) > 1:
        return None
    for norm_idx, gate_idx, gate_slot in ((0, 1, "rhs"), (1, 0, "lhs")):
        if pre_ops and gate_slot not in pre_ops:
            continue
        norm = node_map.get(mul.inputs[norm_idx])
        gate_in = node_map.get(mul.inputs[gate_idx])
        if norm is None or gate_in is None:
            continue
        if gate_in.op != "tensors.reshape" or has_ops(gate_in.attrs):
            continue
        if uses[gate_in.id] != 1 or gate_in.id in protected:
            continue
        if pre_ops:
            if _is_single_unary(pre_ops[gate_slot], "math.sigmoid") is None:
                continue
            up_proj = node_map.get(gate_in.inputs[0])
            sig_node = None
        else:
            sig_node = node_map.get(gate_in.inputs[0])
            if sig_node is None or sig_node.op != "math.sigmoid" or has_ops(sig_node.attrs):
                continue
            if uses[sig_node.id] != 1 or sig_node.id in protected:
                continue
            up_proj = node_map.get(sig_node.inputs[0])
        if up_proj is not None and (not require_dense_projection or (
            up_proj.op == "math.matmul" and not has_ops(up_proj.attrs)
            and uses[up_proj.id] == 1 and up_proj.id not in protected
            and not up_proj.attrs.get("transpose_a") and up_proj.attrs.get("transpose_b")
        )):
            return norm, up_proj, sig_node, gate_in
    return None


def _is_sigmoid_scale_fusion(body) -> float | None:
    if isinstance(body, Fusion) and len(body.nodes) == 3:
        n0, n1, n2 = body.nodes
        if (
            n0.op == "builtin.var" and n1.op == "math.sigmoid" and n1.inputs == (n0.id,)
            and n2.op == "math.scale" and n2.inputs == (n1.id,) and body.output == n2.id
        ):
            return float(n2.attrs["scale"])
    return None


def _find_sibling_injection(
    raw_head: Node, rank: int, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    """Match sibling scale(sigmoid(scale(slice(raw_head, rank:rank+4)))) producing HC injection."""
    raw_t = logical_type(raw_head.type)
    if not isinstance(raw_t, TensorType) or raw_t.rank != 2 or not raw_t.shape[1].is_fixed:
        return None
    for sl in node_map.values():
        if (
            sl.op != "tensors.slice" or sl.inputs != (raw_head.id,) or has_ops(sl.attrs)
            or uses[sl.id] != 1 or sl.id in protected
        ):
            continue
        ranges = Slice.ranges(raw_t, sl.attrs)
        if len(ranges) != 1 or ranges[0][0] != 1:
            continue
        r = ranges[0][1]
        if r.start != rank or r.stop != rank + 4 or r.step != 1:
            continue
        u1 = next((n for n in node_map.values() if sl.id in n.inputs), None)
        if u1 is None or u1.op != "math.scale" or u1.inputs != (sl.id,) or u1.attrs.get("pre_ops"):
            continue
        in_scale = float(u1.attrs["scale"])
        post = u1.attrs.get("post_ops") or ()
        out_scale = _is_sigmoid_scale_fusion(post[0]) if len(post) == 1 else None
        if out_scale is None and len(post) == 2 and _is_single_unary(post[0], "math.sigmoid") is not None:
            sc2 = _is_single_unary(post[1], "math.scale")
            out_scale = float(sc2.attrs["scale"]) if sc2 is not None else None
        if out_scale is not None:
            s1_id, sig_id = f"{u1.id}_s1", f"{u1.id}_sig"
            body = (
                replace(sl, metadata={}),
                Node(s1_id, "math.scale", (sl.id,), sl.type, attrs={"scale": in_scale}),
                Node(sig_id, "math.sigmoid", (s1_id,), sl.type),
                Node(u1.id, "math.scale", (sig_id,), u1.type, attrs={"scale": out_scale}),
            )
            return u1, in_scale, out_scale, body, (sl.id, u1.id)
        if post or uses[u1.id] != 1 or u1.id in protected:
            continue
        u2 = next((n for n in node_map.values() if u1.id in n.inputs), None)
        if u2 is None or u2.op != "math.sigmoid" or u2.inputs != (u1.id,) or u2.attrs.get("pre_ops"):
            continue
        p2 = u2.attrs.get("post_ops") or ()
        if len(p2) == 1:
            sc2 = _is_single_unary(p2[0], "math.scale")
            if sc2 is None:
                continue
            out_scale = float(sc2.attrs["scale"])
            sig_id = f"{u2.id}_sig"
            body = (
                replace(sl, metadata={}), replace(u1, metadata={}),
                Node(sig_id, "math.sigmoid", (u1.id,), u1.type),
                Node(u2.id, "math.scale", (sig_id,), u2.type, attrs={"scale": out_scale}),
            )
            return u2, in_scale, out_scale, body, (sl.id, u1.id, u2.id)
        if p2 or uses[u2.id] != 1 or u2.id in protected:
            continue
        u3 = next((n for n in node_map.values() if u2.id in n.inputs), None)
        if u3 is None or u3.op != "math.scale" or u3.inputs != (u2.id,) or has_ops(u3.attrs):
            continue
        body = tuple(replace(x, metadata={}) for x in (sl, u1, u2, u3))
        return u3, in_scale, float(u3.attrs["scale"]), body, (sl.id, u1.id, u2.id, u3.id)
    return None


def _find_tap_cast(node: Node, node_map: Mapping[str, Node]) -> Node | None:
    """Match speculative bf16 hidden tap cast(mixed, bfloat16) consuming HC up-collapse output."""
    for user in node_map.values():
        if (
            user.op == "tensors.cast" and user.inputs == (node.id,) and not has_ops(user.attrs)
            and logical_type(user.type).dtype == DType.BFLOAT16
            and user.metadata.get("speculative_hidden_tap")
        ):
            return user
    return None


def _emit_hc_up_region(node, outer_inputs, body, dead_ids, hint, inj, tap, node_map):
    if inj is None and tap is None:
        chain = tuple(node_map[nid] for nid in dead_ids if nid in node_map) + (node,)
        fused = _build_region_node(
            node.id, outer_inputs, tuple(body), (node.id,),
            pattern="residual_stream_mix", schedule_hint=hint, metadata=node.metadata,
        )
        return (fused,), tuple(dead_ids), chain, "residual_stream_mix", "hc_up_collapse"
    fused_id = f"{node.id}_hc_up"
    while fused_id in node_map:
        fused_id += "_"
    out_ids, extra_gets = [node.id], []
    if inj is not None:
        inj_root, inj_in, inj_out, inj_body, inj_dead = inj
        body.extend(inj_body)
        dead_ids.extend(inj_dead)
        hint.update(has_injection=True, inj_in_scale=inj_in, inj_out_scale=inj_out)
        out_ids.append(inj_root.id)
        extra_gets.append(Node(
            inj_root.id, "builtin.get_item", (fused_id,), inj_root.type,
            attrs={"index": len(out_ids) - 1}, metadata=inj_root.metadata,
        ))
    if tap is not None:
        body.append(replace(tap, metadata={}))
        dead_ids.append(tap.id)
        hint["has_tap"] = True
        out_ids.append(tap.id)
        extra_gets.append(Node(
            tap.id, "builtin.get_item", (fused_id,), tap.type,
            attrs={"index": len(out_ids) - 1}, metadata=tap.metadata,
        ))
    chain = tuple(node_map[nid] for nid in dead_ids if nid in node_map) + (node,)
    fused = _build_region_node(
        fused_id, outer_inputs, tuple(body), tuple(out_ids),
        pattern="residual_stream_mix", schedule_hint=hint, metadata=node.metadata,
    )
    get_mixed = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 0}, metadata=node.metadata)
    return (fused, get_mixed, *extra_gets), tuple(dead_ids), chain, "residual_stream_mix", "hc_up_collapse"


@register_fusion_matcher(
    name="FuseHcUpCollapse", pattern="residual_stream_mix", egraph=False, multi_output=True, order=12,
)
def _match_hc_up_collapse(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if node.op not in ("math.scale", "math.reduce_sum", "tensors.cast") or not _is_single_owner_float(node.type):
        return None
    unpacked = _unpack_scale_reduce(node, node_map, uses, protected)
    if unpacked is None:
        return None
    red, scale_node, outer_cast, stream_scale, dead = unpacked
    if tuple(red.attrs.get("axes", ())) != (1,) or bool(red.attrs.get("keep_dims", False)):
        return None
    weighted = node_map.get(red.inputs[0])
    if weighted is None or uses[weighted.id] != 1 or weighted.id in protected:
        return None
    inner_cast: Node | None = None
    if weighted.op == "tensors.cast" and not has_ops(weighted.attrs):
        inner_cast = weighted
        dead.append(inner_cast.id)
        mul = node_map.get(inner_cast.inputs[0])
    else:
        mul = weighted
    if mul is None or uses[mul.id] != 1 or mul.id in protected:
        return None
    parts = _unpack_norm_mul_gate(mul, node_map, uses, protected)
    if parts is None:
        return None
    norm, up_proj, sig_node, reshape_node = parts
    head, up_weight = node_map.get(up_proj.inputs[0]), node_map.get(up_proj.inputs[1])
    if head is None or not _is_q8_block32_weight(up_weight, node_map):
        return None
    norm_t, head_t, out_t = logical_type(norm.type), logical_type(head.type), logical_type(node.type)
    if (
        not isinstance(norm_t, TensorType) or norm_t.rank != 3
        or not isinstance(head_t, TensorType) or head_t.rank != 2
        or not isinstance(out_t, TensorType) or out_t.rank != 2
        or norm_t.shape[0] != head_t.shape[0] or norm_t.shape[0] != out_t.shape[0]
    ):
        return None
    hc_count, hidden, rank = norm_t.shape[1].fixed_value, norm_t.shape[2].fixed_value, head_t.shape[1].fixed_value
    if hc_count != 4 or hidden is None or hidden % 64 != 0 or out_t.shape[1].fixed_value != hidden or rank != 256:
        return None
    raw_head, head_scale, head_silu, head_body, head_dead = _unpack_head_silu_scale_slice(
        head, rank, node_map, uses, protected,
    )
    outer_inputs = (raw_head, norm, up_weight)
    if len({n.id for n in outer_inputs}) != 3:
        return None
    bare_up = replace(up_proj, metadata={})
    bare_sig = (
        replace(sig_node, metadata={})
        if sig_node is not None
        else Node(f"{up_proj.id}_sig", "math.sigmoid", (bare_up.id,), bare_up.type)
    )
    bare_reshape = Node(reshape_node.id, "tensors.reshape", (bare_sig.id,), reshape_node.type, attrs=reshape_node.attrs)
    bare_mul = Node(mul.id, "math.mul", (norm.id, bare_reshape.id), mul.type)
    body: list[Node] = [*head_body, bare_up, bare_sig, bare_reshape, bare_mul]
    red_in = bare_mul.id
    if inner_cast is not None:
        body.append(replace(inner_cast, metadata={}))
        red_in = inner_cast.id
    red_id = f"{red.id}_red" if scale_node is None and outer_cast is None else red.id
    bare_red = Node(
        red_id, "math.reduce_sum", (red_in,), red.type, attrs={"axes": red.attrs["axes"], "keep_dims": False},
    )
    body.append(bare_red)
    if scale_node is not None:
        body.append(replace(scale_node, metadata={}))
        if outer_cast is not None:
            body.append(replace(outer_cast, metadata={}))
    else:
        scale_id = node.id if outer_cast is None else f"{red.id}_scale"
        body.append(Node(scale_id, "math.scale", (bare_red.id,), bare_red.type, attrs={"scale": stream_scale}))
        if outer_cast is not None:
            body.append(Node(outer_cast.id, "tensors.cast", (scale_id,), outer_cast.type, attrs=outer_cast.attrs))
    sig_dead = [sig_node.id] if sig_node is not None else []
    dead_ids = [*head_dead, up_proj.id, *sig_dead, reshape_node.id, mul.id, *dead]
    hint: dict[str, object] = {
        "fusion_kind": "hc_up_collapse", "hc_count": hc_count, "hidden_size": hidden, "rank": rank,
        "stream_scale": stream_scale, "head_scale": head_scale, "head_silu": head_silu,
    }
    inj = _find_sibling_injection(raw_head, rank, node_map, uses, protected) if head_dead else None
    tap = _find_tap_cast(node, node_map)
    return _emit_hc_up_region(node, outer_inputs, body, dead_ids, hint, inj, tap, node_map)


@register_fusion_matcher(
    name="FuseHcNormDown", pattern="residual_stream_mix", root_op="math.matmul",
    egraph=False, multi_output=True, order=11,
)
def _match_hc_norm_down(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    if (
        node.op != "math.matmul" or has_ops(node.attrs) or not _is_single_owner_float(node.type)
        or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
    ):
        return None
    flat = node_map.get(node.inputs[0])
    down_w = node_map.get(node.inputs[1])
    if (
        flat is None or flat.op != "tensors.reshape" or has_ops(flat.attrs)
        or uses[flat.id] != 1 or flat.id in protected
        or not _is_q8_block32_weight(down_w, node_map)
    ):
        return None
    norm = node_map.get(flat.inputs[0])
    if (
        norm is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
        or norm.id in protected or not _is_single_owner_float(norm.type)
    ):
        return None
    norm_t = logical_type(norm.type)
    flat_t = logical_type(flat.type)
    down_t = logical_type(node.type)
    if (
        not isinstance(norm_t, TensorType) or norm_t.rank != 3 or norm_t.dtype != DType.FLOAT32
        or norm_t.shape[1].fixed_value != 4 or norm_t.shape[2].fixed_value != 2048
        or not isinstance(flat_t, TensorType) or flat_t.rank != 2 or flat_t.shape[1].fixed_value != 8192
        or not isinstance(down_t, TensorType) or down_t.rank != 2 or not down_t.shape[1].is_fixed
        or down_t.shape[1].fixed_value > 512
    ):
        return None
    grouped = node_map.get(norm.inputs[0])
    affine = node_map.get(norm.inputs[1])
    if (
        grouped is None or affine is None or grouped.op != "tensors.reshape" or has_ops(grouped.attrs)
        or uses[grouped.id] != 1 or grouped.id in protected
    ):
        return None
    src = node_map.get(grouped.inputs[0])
    if src is None:
        return None
    src_t = logical_type(src.type)
    if (
        not isinstance(src_t, TensorType) or src_t.rank != 2
        or src_t.dtype != DType.FLOAT32 or src_t.shape[1].fixed_value != 8192
    ):
        return None

    from flagmega.compiler.ops.fused.fuse_gated_blocks import _match_outer_gated_add_parts

    outer_res = _match_outer_gated_add_parts(src, node_map, uses, protected, peel_gate=False)
    fused_id = f"{node.id}_hc_norm_down"
    while fused_id in node_map:
        fused_id += "_"

    base_hint = {
        "fusion_kind": "hc_norm_down",
        "hc_count": 4,
        "hidden_size": 2048,
        "width": 8192,
        "out_width": down_t.shape[1].fixed_value,
        "epsilon": float(norm.attrs.get("epsilon", 1e-6)),
        "weight_bias": float(norm.attrs.get("weight_bias", 0.0)),
    }
    norm_body = replace(norm, metadata={})
    down_body = replace(node, metadata={})
    if outer_res is not None:
        res, branch, gate, streams, hidden, add_body, add_dead, add_chain, gate_hint = outer_res
        if streams != 4 or hidden != 2048 or len({res.id, branch.id, gate.id, affine.id, down_w.id}) != 5:
            outer_res = None
    if outer_res is not None:
        res, branch, gate, _s, _h, add_body, add_dead, add_chain, gate_hint = outer_res
        add_out = replace(src, metadata={})
        body = (
            *add_body, add_out, replace(grouped, metadata={}), norm_body, replace(flat, metadata={}), down_body,
        )
        fused = _build_region_node(
            fused_id, (res, branch, gate, affine, down_w), body, (add_out.id, norm_body.id, down_body.id),
            pattern="residual_stream_mix",
            schedule_hint={**base_hint, "has_residual": True, **gate_hint},
            metadata=node.metadata,
        )
        get_upd = Node(src.id, "builtin.get_item", (fused.id,), src.type, attrs={"index": 0}, metadata=src.metadata)
        get_norm = Node(norm.id, "builtin.get_item", (fused.id,), norm.type, attrs={"index": 1}, metadata=norm.metadata)
        get_down = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 2}, metadata=node.metadata)
        dead = (src.id, *add_dead, grouped.id, norm.id, flat.id)
        chain = (*add_chain, norm, node)
        return (fused, get_upd, get_norm, get_down), dead, chain, "residual_stream_mix", "hc_norm_down"

    if len({src.id, affine.id, down_w.id}) != 3:
        return None
    body = (replace(grouped, metadata={}), norm_body, replace(flat, metadata={}), down_body)
    fused = _build_region_node(
        fused_id, (src, affine, down_w), body, (norm_body.id, down_body.id),
        pattern="residual_stream_mix",
        schedule_hint={**base_hint, "has_residual": False},
        metadata=node.metadata,
    )
    get_norm = Node(norm.id, "builtin.get_item", (fused.id,), norm.type, attrs={"index": 0}, metadata=norm.metadata)
    get_down = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 1}, metadata=node.metadata)
    dead = (norm.id, grouped.id, flat.id)
    chain = (norm, node)
    return (fused, get_norm, get_down), dead, chain, "residual_stream_mix", "hc_norm_down"
