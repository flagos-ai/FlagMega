# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Region emitters for SM120 NVFP4-5D (128 < M <= 640) transformer blocks."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.ops.fused.fuse_gelu_match import append_gelu_tanh_body
from flagmega.compiler.ops.fused.fuse_nvfp4_5d_matchers import PrefixBlock
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.compiler.ops.fused.pack_nvfp4_weights import (
    concat_global_scales,
    fixed_shape,
    fresh_id,
    interleave_head_halves,
    interleave_pair_stride,
    materialize_1d_bias,
    swizzle_nvfp4_scales,
    unpack_nvfp4_weight_parts,
)
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import Node


def s_rows_for_m(m: int) -> int:
    return 128 if m % 128 == 0 else 64


def _make_5d_mm_body(
    base_id: str, q_in: Node, ag_in: Node, w_cat: Node, s_swz: Node, g_cat: Node,
    k: int, scale_rows: int, existing: set[str],
) -> tuple[list[Node], Node]:
    dq = make_node(fresh_id(f"{base_id}_dq", existing), "tensors.dequantize", (q_in,), attrs={"dtype": "bfloat16"})
    ag_r = make_node(fresh_id(f"{base_id}_agr", existing), "tensors.reshape", (ag_in,), attrs={"shape": (1, 1)})
    if len(fixed_shape(g_cat.type) or ()) == 1:
        g_s = make_node(
            fresh_id(f"{base_id}_gs", existing), "math.reduce_sum", (g_cat,),
            attrs={"axes": (0,), "keep_dims": True},
        )
        g_r = make_node(fresh_id(f"{base_id}_gr", existing), "tensors.reshape", (g_s,), attrs={"shape": (1, 1)})
        g_ops = [g_s, g_r]
    else:
        g_r = g_cat
        g_ops = []
    g_eff = make_node(fresh_id(f"{base_id}_geff", existing), "math.mul", (g_r, ag_r))
    dw = make_node(
        fresh_id(f"{base_id}_qw", existing), "tensors.quantize", (w_cat, s_swz, g_eff),
        attrs={
            "encoding": "nvfp4", "logical_dtype": "bfloat16", "logical_width": k,
            "scale_block": (1, 16), "dequant_dtype": "bfloat16", "swizzled_scales": True,
            "scale_block_rows": scale_rows,
        },
    )
    mm = make_node(fresh_id(f"{base_id}_mm", existing), "math.matmul", (dq, dw), attrs={"transpose_b": True})
    return [dq, ag_r, *g_ops, g_eff, dw, mm], mm


def emit_qkv_5d(
    node: Node, blk: PrefixBlock, q_in: Node, ag_in: Node, s_rows_a: int,
    nmap: Mapping[str, Node], existing: set[str], out_nodes: list[Node],
) -> tuple[Node, list[Node]]:
    p = blk.payload
    m, k, hd = int(p["m"]), int(p["k"]), int(p["head_dim"])
    widths = tuple(int(w) for w in p["widths"])
    total_n = sum(widths)
    has_bias = bool(p["has_bias"])
    rot_flags = tuple(bool(r) for r in p["rot_flags"])
    modes = tuple(int(md) for md in p["modes"])
    rope_tbl = p["rope_table"]
    w_parts, s_parts, g_parts, b_parts = [], [], [], []
    for idx, mm_node in enumerate(p["members"]):
        wc, ws, wg, _, _ = unpack_nvfp4_weight_parts(nmap[mm_node.inputs[1]], nmap, existing, out_nodes)
        if rope_tbl is not None:
            wc = interleave_head_halves(wc, hd, existing, out_nodes)
            ws = interleave_head_halves(ws, hd, existing, out_nodes)
        w_parts.append(wc)
        s_parts.append(ws)
        g_parts.append(wg)
        if has_bias:
            b_node, b_sl = p["biases"][idx]
            b_parts.append(materialize_1d_bias(b_node, bool(b_sl), widths[idx], existing, out_nodes))
    w_cat = make_node(fresh_id(f"{node.id}_qw", existing), "tensors.concat", tuple(w_parts), attrs={"axis": 0})
    s_cat = make_node(fresh_id(f"{node.id}_qs", existing), "tensors.concat", tuple(s_parts), attrs={"axis": 0})
    out_nodes.extend((w_cat, s_cat))
    s_swz = swizzle_nvfp4_scales(s_cat, total_n, k // 16, 128, existing, out_nodes)
    g_cat = concat_global_scales(tuple(g_parts), existing, out_nodes)
    b_cat = None
    if has_bias:
        b_cat = make_node(fresh_id(f"{node.id}_qb", existing), "tensors.concat", tuple(b_parts), attrs={"axis": 0})
        out_nodes.append(b_cat)
    body, mm_all = _make_5d_mm_body(node.id, q_in, ag_in, w_cat, s_swz, g_cat, k, 128, existing)
    if b_cat is not None:
        bb = make_node(
            fresh_id(f"{node.id}_bb", existing), "tensors.broadcast_to", (b_cat,),
            attrs={"shape": (m, total_n)},
        )
        mm_all = make_node(fresh_id(f"{node.id}_ba", existing), "math.add", (mm_all, bb))
        body.extend((bb, mm_all))
    out_refs: list[Node] = []
    out_target_ids: list[str] = []
    out_slots: list[str] = []
    offset = 0
    for idx, width in enumerate(widths):
        sl = make_node(
            fresh_id(f"{node.id}_sl{idx}", existing), "tensors.slice", (mm_all,),
            attrs={"axes": (1,), "starts": (offset,), "ends": (offset + width,)},
        )
        body.append(sl)
        cur = sl
        if rope_tbl is not None:
            cur = make_node(
                fresh_id(f"{node.id}_r{idx}", existing), "tensors.reshape", (cur,),
                attrs={"shape": (m, width // hd, hd)},
            )
            body.append(cur)
            if rot_flags[idx]:
                cur = make_node(
                    fresh_id(f"{node.id}_rp{idx}", existing), "nn.rope", (cur, rope_tbl),
                    attrs={"interleaved": False, "round_products": False},
                )
                body.append(cur)
        if modes[idx] != 1:
            out_refs.append(cur)
            out_target_ids.append(p["bf16_outs"][idx].id)
            out_slots.append(f"bf16_{idx}")
        if modes[idx] != 0:
            fp8_n = make_node(
                fresh_id(f"{node.id}_f8_{idx}", existing), "tensors.cast", (cur,),
                attrs={"dtype": "float8_e4m3fn"},
            )
            body.append(fp8_n)
            out_refs.append(fp8_n)
            out_target_ids.append(p["fp8_outs"][idx].id)
            out_slots.append(f"fp8_{idx}")
        offset += width
    outer = [q_in, ag_in, w_cat, s_swz, g_cat]
    if b_cat is not None:
        outer.append(b_cat)
    if rope_tbl is not None:
        outer.append(rope_tbl)
    fused = _build_region_node(
        fresh_id(f"{node.id}_qkv5d", existing), tuple(outer), tuple(body), tuple(r.id for r in out_refs),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "nvfp4_qkv", "m": m, "k": k, "widths": list(widths),
            "s_rows_a": s_rows_a, "s_rows_b": 128, "has_bias": has_bias,
            "has_rope": rope_tbl is not None, "head_dim": hd if rope_tbl is not None else 256,
            "rot_flags": list(rot_flags), "modes": list(modes), "out_slots": out_slots,
        },
        metadata=node.metadata,
    )
    getters = [make_node(tid, "builtin.get_item", (fused,), attrs={"index": i}) for i, tid in enumerate(out_target_ids)]
    return fused, getters


def emit_geglu_5d(
    node: Node, blk: PrefixBlock, q_in: Node, ag_in: Node, s_rows_a: int,
    nmap: Mapping[str, Node], existing: set[str], out_nodes: list[Node],
) -> Node:
    p = blk.payload
    m, n, k, emit_nvfp4 = int(p["m"]), int(p["n"]), int(p["k"]), bool(p["emit_nvfp4"])
    s_out_rows = 128 if emit_nvfp4 else 0
    wgc, wgs, wgg, _, _ = unpack_nvfp4_weight_parts(nmap[p["gate_mm"].inputs[1]], nmap, existing, out_nodes)
    wuc, wus, wug, _, _ = unpack_nvfp4_weight_parts(nmap[p["up_mm"].inputs[1]], nmap, existing, out_nodes)
    w_int = interleave_pair_stride(wgc, wuc, 8, existing, out_nodes)
    s_int = interleave_pair_stride(wgs, wus, 8, existing, out_nodes)
    s_swz = swizzle_nvfp4_scales(s_int, 2 * n, k // 16, 128, existing, out_nodes)
    g_cat = concat_global_scales((wgg, wug), existing, out_nodes)
    body, mm_all = _make_5d_mm_body(node.id, q_in, ag_in, w_int, s_swz, g_cat, k, 128, existing)
    rsh = make_node(
        fresh_id(f"{node.id}_ri", existing), "tensors.reshape", (mm_all,),
        attrs={"shape": (m, n // 8, 2, 8)},
    )
    sg_i = make_node(
        fresh_id(f"{node.id}_sgi", existing), "tensors.slice", (rsh,),
        attrs={"axes": (2,), "starts": (0,), "ends": (1,)},
    )
    su_i = make_node(
        fresh_id(f"{node.id}_sui", existing), "tensors.slice", (rsh,),
        attrs={"axes": (2,), "starts": (1,), "ends": (2,)},
    )
    sg = make_node(fresh_id(f"{node.id}_sg", existing), "tensors.reshape", (sg_i,), attrs={"shape": (m, n)})
    su = make_node(fresh_id(f"{node.id}_su", existing), "tensors.reshape", (su_i,), attrs={"shape": (m, n)})
    body.extend((rsh, sg_i, su_i, sg, su))
    act_g = append_gelu_tanh_body(node.id, sg, existing, body, fresh_id)
    pr = make_node(fresh_id(f"{node.id}_pr", existing), "math.mul", (act_g, su))
    body.append(pr)
    out_ref = pr
    if emit_nvfp4:
        qn = make_node(fresh_id(f"{node.id}_q", existing), "tensors.quantize", (pr,), attrs={"encoding": "nvfp4"})
        body.append(qn)
        out_ref = qn
    return _build_region_node(
        node.id, (q_in, ag_in, w_int, s_swz, g_cat), tuple(body), (out_ref.id,),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "nvfp4_geglu", "m": m, "n": n, "k": k,
            "s_rows_a": s_rows_a, "s_rows_b": 128, "nvfp4_scale_rows": s_out_rows,
            "s_out_rows": s_out_rows, "global_scale": 8.0 if emit_nvfp4 else 1.0,
        },
        metadata=node.metadata,
    )


def emit_linear_5d(
    node: Node, blk: PrefixBlock, q_in: Node, ag_in: Node, s_rows_a: int,
    nmap: Mapping[str, Node], existing: set[str], out_nodes: list[Node],
) -> Node:
    p = blk.payload
    m, n, k = int(p["m"]), int(p["n"]), int(p["k"])
    gelu, emit_nvfp4 = bool(p["gelu"]), bool(p["emit_nvfp4"])
    s_out_rows = s_rows_for_m(m) if emit_nvfp4 else 0
    wc, ws, wg, _, _ = unpack_nvfp4_weight_parts(nmap[p["mm"].inputs[1]], nmap, existing, out_nodes)
    s_swz = swizzle_nvfp4_scales(ws, n, k // 16, 128, existing, out_nodes)
    bias = (
        materialize_1d_bias(p["bias"], bool(p["bias_needs_slice"]), n, existing, out_nodes)
        if p["bias"] is not None else None
    )
    res = nmap[p["residual"].id] if p["residual"] is not None else None
    body, cur = _make_5d_mm_body(node.id, q_in, ag_in, wc, s_swz, wg, k, 128, existing)
    if bias is not None:
        bb = make_node(fresh_id(f"{node.id}_bb", existing), "tensors.broadcast_to", (bias,), attrs={"shape": (m, n)})
        cur = make_node(fresh_id(f"{node.id}_ba", existing), "math.add", (cur, bb))
        body.extend((bb, cur))
    if gelu:
        cur = append_gelu_tanh_body(node.id, cur, existing, body, fresh_id)
    if res is not None:
        cur = make_node(fresh_id(f"{node.id}_ra", existing), "math.add", (res, cur))
        body.append(cur)
    if emit_nvfp4:
        cur = make_node(fresh_id(f"{node.id}_q", existing), "tensors.quantize", (cur,), attrs={"encoding": "nvfp4"})
        body.append(cur)
    outer = [q_in, ag_in, wc, s_swz, wg]
    if bias is not None:
        outer.append(bias)
    if res is not None:
        outer.append(res)
    return _build_region_node(
        node.id, tuple(outer), tuple(body), (cur.id,),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "nvfp4_linear_epilogue", "m": m, "n": n, "k": k,
            "s_rows_a": s_rows_a, "s_rows_b": 128, "nvfp4_scale_rows": s_out_rows,
            "s_out_rows": s_out_rows, "global_scale": 1.0,
            "has_bias": bias is not None, "has_residual": res is not None, "apply_gelu": gelu,
        },
        metadata=node.metadata,
    )


def emit_splitk_res_norm_5d(
    node: Node, blk: PrefixBlock, q_in: Node, ag_in: Node, s_rows_a: int,
    nmap: Mapping[str, Node], existing: set[str], out_nodes: list[Node],
) -> tuple[Node, list[Node]]:
    p = blk.payload
    m, n, k, emit_res = int(p["m"]), int(p["n"]), int(p["k"]), bool(p["emit_res"])
    s_out_rows = s_rows_for_m(m)
    wc, ws, wg, _, _ = unpack_nvfp4_weight_parts(nmap[p["mm"].inputs[1]], nmap, existing, out_nodes)
    s_swz = swizzle_nvfp4_scales(ws, n, k // 16, 128, existing, out_nodes)
    res, nw = nmap[p["residual"].id], p["norm_weight"]
    body, mm = _make_5d_mm_body(node.id, q_in, ag_in, wc, s_swz, wg, k, 128, existing)
    r_add = make_node(fresh_id(f"{node.id}_ra", existing), "math.add", (res, mm))
    rf = make_node(fresh_id(f"{node.id}_rf", existing), "tensors.cast", (r_add,), attrs={"dtype": "float32"})
    rn = make_node(
        fresh_id(f"{node.id}_rn", existing), "nn.rms_norm", (rf, nw),
        attrs={"epsilon": float(p["epsilon"]), "weight_bias": float(p["weight_bias"])},
    )
    rb = make_node(fresh_id(f"{node.id}_rb", existing), "tensors.cast", (rn,), attrs={"dtype": "bfloat16"})
    qn = make_node(fresh_id(f"{node.id}_q", existing), "tensors.quantize", (rb,), attrs={"encoding": "nvfp4"})
    body.extend((r_add, rf, rn, rb, qn))
    out_ids = (r_add.id, qn.id) if emit_res else (qn.id,)
    reg_id = fresh_id(f"{node.id}_skrn", existing) if emit_res else node.id
    fused = _build_region_node(
        reg_id, (q_in, ag_in, wc, s_swz, wg, res, nw), tuple(body), out_ids,
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "nvfp4_splitk_residual_norm", "m": m, "n": n, "k": k,
            "s_rows_a": s_rows_a, "s_rows_b": 128, "nvfp4_scale_rows": s_out_rows,
            "s_out_rows": s_out_rows, "emit_res": emit_res,
            "epsilon": float(p["epsilon"]), "weight_offset": float(p["weight_bias"]),
        },
        metadata=node.metadata,
    )
    if not emit_res:
        return fused, []
    g0 = make_node(p["res_out"].id, "builtin.get_item", (fused,), attrs={"index": 0})
    g1 = make_node(p["norm_out"].id, "builtin.get_item", (fused,), attrs={"index": 1})
    return fused, [g0, g1]


__all__ = [
    "emit_geglu_5d",
    "emit_linear_5d",
    "emit_qkv_5d",
    "emit_splitk_res_norm_5d",
    "s_rows_for_m",
]
