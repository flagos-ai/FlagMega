# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Region emitters for SM120 Skinny-M (1 <= M <= 15) deferred-RMS NVFP4 + Split-KV FP8 GQA blocks."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_gelu_match import append_gelu_tanh_body
from flagmega.compiler.ops.fused.fuse_skinny_matchers import SkinnyBlock
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.compiler.ops.fused.pack_nvfp4_weights import (
    concat_global_scales,
    fresh_id,
    interleave_head_halves,
    interleave_pair_stride,
    materialize_1d_bias,
    swizzle_nvfp4_scales,
    unpack_nvfp4_weight_parts,
)
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, Node, logical_type, tensor_type
from flagmega.ir.types.distributed_inference import broadcast_ir_type


def make_deferred_outputs(
    base_id: str, hidden_var: Node, scale_var: Node | None, shift_var: Node | None,
    m: int, n: int, psq_groups: int, scale_offset: float, existing: set[str],
) -> tuple[tuple[Node, ...], tuple[str, ...]]:
    x_f32 = make_node(
        fresh_id(f"{base_id}_f32", existing), "tensors.cast", (hidden_var,), attrs={"dtype": "float32"},
    )
    xr = make_node(
        fresh_id(f"{base_id}_xr", existing), "tensors.reshape", (x_f32,),
        attrs={"shape": (m, psq_groups, n // psq_groups)},
    )
    xsq = make_node(fresh_id(f"{base_id}_xsq", existing), "math.mul", (xr, xr))
    psq = make_node(
        fresh_id(f"{base_id}_psq", existing), "math.reduce_sum", (xsq,),
        attrs={"axes": (2,), "keep_dims": False},
    )
    body: list[Node] = [x_f32, xr, xsq, psq]
    if scale_var is None or shift_var is None:
        return tuple(body), (hidden_var.id, psq.id)
    one = make_node(
        fresh_id(f"{base_id}_one", existing), "builtin.splat_const", (),
        attrs={"result_type": logical_type(scale_var.type), "value": scale_offset},
    )
    body.append(one)
    if hasattr(scale_var.type, "placement"):
        one = make_node(
            fresh_id(f"{base_id}_one_d", existing), "distributed.sharded_view", (one,),
            attrs={"new_type": scale_var.type},
        )
        body.append(one)
    s_plus = make_node(fresh_id(f"{base_id}_sp", existing), "math.add", (scale_var, one))
    s_b = make_node(
        fresh_id(f"{base_id}_sb", existing), "tensors.broadcast_to", (s_plus,), attrs={"shape": (m, n)},
    )
    scaled = make_node(fresh_id(f"{base_id}_sc", existing), "math.mul", (hidden_var, s_b))
    sh_r = make_node(
        fresh_id(f"{base_id}_shr", existing), "tensors.reshape", (shift_var,), attrs={"shape": (1, n)},
    )
    stacked = make_node(
        fresh_id(f"{base_id}_stk", existing), "tensors.concat", (scaled, sh_r), attrs={"axis": 0},
    )
    q_def = make_node(
        fresh_id(f"{base_id}_qdef", existing), "tensors.quantize", (stacked,), attrs={"encoding": "nvfp4"},
    )
    body.extend((s_plus, s_b, scaled, sh_r, stacked, q_def))
    return tuple(body), (hidden_var.id, q_def.id, psq.id)


def _build_deferred_matmul_body(
    base_id: str, q_in: Node, psq_in: Node, w_cat: Node, s_swz: Node, g_cat: Node,
    m: int, k: int, scale_rows: int, existing: set[str], epsilon: float = 1e-6,
) -> tuple[list[Node], Node]:
    dq = make_node(
        fresh_id(f"{base_id}_dq", existing), "tensors.dequantize", (q_in,), attrs={"dtype": "bfloat16"},
    )
    g_sum = make_node(
        fresh_id(f"{base_id}_gsum", existing), "math.reduce_sum", (g_cat,),
        attrs={"axes": (0,), "keep_dims": True},
    )
    g_sc = make_node(
        fresh_id(f"{base_id}_gsc", existing), "tensors.reshape", (g_sum,), attrs={"shape": (1, 1)},
    )
    dw = make_node(
        fresh_id(f"{base_id}_qw", existing), "tensors.quantize", (w_cat, s_swz, g_sc),
        attrs={
            "encoding": "nvfp4", "logical_dtype": "bfloat16", "logical_width": k,
            "scale_block": (1, 16), "dequant_dtype": "bfloat16", "swizzled_scales": True,
            "scale_block_rows": scale_rows,
        },
    )
    sl_x = make_node(
        fresh_id(f"{base_id}_slx", existing), "tensors.slice", (dq,),
        attrs={"axes": (0,), "starts": (0,), "ends": (m,)},
    )
    sl_sh = make_node(
        fresh_id(f"{base_id}_slsh", existing), "tensors.slice", (dq,),
        attrs={"axes": (0,), "starts": (m,), "ends": (m + 1,)},
    )
    sh_b = make_node(
        fresh_id(f"{base_id}_shb", existing), "tensors.broadcast_to", (sl_sh,), attrs={"shape": (m, k)},
    )
    psq_s = make_node(
        fresh_id(f"{base_id}_psqs", existing), "math.reduce_sum", (psq_in,),
        attrs={"axes": (1,), "keep_dims": True},
    )
    psq_z = make_node(fresh_id(f"{base_id}_psqz", existing), "math.scale", (psq_s,), attrs={"scale": 0.0})
    psq_bf = make_node(
        fresh_id(f"{base_id}_psqbf", existing), "tensors.cast", (psq_z,), attrs={"dtype": "bfloat16"},
    )
    psq_b = make_node(
        fresh_id(f"{base_id}_psqb", existing), "tensors.broadcast_to", (psq_bf,), attrs={"shape": (m, k)},
    )
    one_w = make_node(
        fresh_id(f"{base_id}_onew", existing), "builtin.splat_const", (),
        attrs={"result_type": tensor_type(DType.FLOAT32, (k,)), "value": 1.0},
    )
    extra_d: list[Node] = [one_w]
    if hasattr(sl_x.type, "placement"):
        one_w = make_node(
            fresh_id(f"{base_id}_onew_d", existing), "distributed.sharded_view", (one_w,),
            attrs={"new_type": broadcast_ir_type(tensor_type(DType.FLOAT32, (k,)), sl_x.type.placement)},
        )
        extra_d.append(one_w)
    sl_f32 = make_node(fresh_id(f"{base_id}_slf", existing), "tensors.cast", (sl_x,), attrs={"dtype": "float32"})
    norm_f32 = make_node(
        fresh_id(f"{base_id}_rms", existing), "nn.rms_norm", (sl_f32, one_w),
        attrs={"epsilon": epsilon, "weight_bias": 0.0},
    )
    norm_bf = make_node(fresh_id(f"{base_id}_rmsb", existing), "tensors.cast", (norm_f32,), attrs={"dtype": "bfloat16"})
    shifted = make_node(fresh_id(f"{base_id}_shadd", existing), "math.add", (norm_bf, sh_b))
    x_eff = make_node(fresh_id(f"{base_id}_xeff", existing), "math.add", (shifted, psq_b))
    mm = make_node(
        fresh_id(f"{base_id}_mm", existing), "math.matmul", (x_eff, dw), attrs={"transpose_b": True},
    )
    return [
        dq, g_sum, g_sc, dw, sl_x, sl_sh, sh_b, psq_s, psq_z, psq_bf, psq_b,
        *extra_d, sl_f32, norm_f32, norm_bf, shifted, x_eff, mm,
    ], mm


def emit_skinny_dense(
    node: Node, blk: SkinnyBlock, cons: SkinnyBlock,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    def_q: dict[str, str], def_psq: dict[str, str],
) -> None:
    p = blk.payload
    m, n, k, bn = int(p["m"]), int(p["n"]), int(p["k"]), 32
    bias = materialize_1d_bias(p["bias"], bool(p["bias_needs_slice"]), n, existing, out_nodes)
    scale, shift, so = cons.payload["scale"], cons.payload["shift"], float(cons.payload["weight_bias"])
    c_in = make_node(
        fresh_id(f"{node.id}_c", existing), "tensors.cast", (p["action"],), attrs={"dtype": "bfloat16"},
    )
    mm = make_node(
        fresh_id(f"{node.id}_mm", existing), "math.matmul", (c_in, p["weight"]), attrs={"transpose_b": True},
    )
    bb = make_node(
        fresh_id(f"{node.id}_bb", existing), "tensors.broadcast_to", (bias,), attrs={"shape": (m, n)},
    )
    hid = make_node(fresh_id(f"{node.id}_h", existing), "math.add", (mm, bb))
    dbody, douts = make_deferred_outputs(node.id, hid, scale, shift, m, n, n // bn, so, existing)
    fused = _build_region_node(
        fresh_id(f"{node.id}_skinny_in", existing),
        (p["action"], p["weight"], bias, scale, shift), (c_in, mm, bb, hid, *dbody), douts,
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "skinny_dense_deferred_nvfp4",
            "m": m, "n": n, "k": k, "bn": bn, "psq_groups": n // bn, "scale_offset": so,
        },
        metadata=node.metadata,
    )
    gh = make_node(node.id, "builtin.get_item", (fused,), attrs={"index": 0})
    gq = make_node(fresh_id(f"{node.id}_dq", existing), "builtin.get_item", (fused,), attrs={"index": 1})
    gp = make_node(fresh_id(f"{node.id}_psq", existing), "builtin.get_item", (fused,), attrs={"index": 2})
    def_q[node.id], def_psq[node.id] = gq.id, gp.id
    nmap[gh.id], nmap[gq.id], nmap[gp.id] = gh, gq, gp
    out_nodes.extend((fused, gh, gq, gp))


def emit_skinny_qkv(
    node: Node, blk: SkinnyBlock, prod: SkinnyBlock,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    def_q: dict[str, str], def_psq: dict[str, str], rewritten: dict[str, Node],
) -> None:
    p = blk.payload
    q_in, psq_in = nmap[def_q[prod.anchor_id]], nmap[def_psq[prod.anchor_id]]
    m, k, hq, hk, hd = int(p["m"]), int(p["k"]), int(p["hq"]), int(p["hk"]), int(p["head_dim"])
    fp8_out = bool(p["fp8_out"])
    bn = 32 if (hd // 2) % 32 == 0 else 16
    srows = 64 if (2 * bn) >= 64 else 32
    w_parts, s_parts, g_parts, total_n = [], [], [], 0
    for mm_node in (p["q_mm"], p["k_mm"], p["v_mm"]):
        wc, ws, wg, ni, _ = unpack_nvfp4_weight_parts(nmap[mm_node.inputs[1]], nmap, existing, out_nodes)
        w_parts.append(interleave_head_halves(wc, hd, existing, out_nodes))
        s_parts.append(interleave_head_halves(ws, hd, existing, out_nodes))
        g_parts.append(wg)
        total_n += ni
    w_cat = make_node(
        fresh_id(f"{node.id}_qkv_w", existing), "tensors.concat", tuple(w_parts), attrs={"axis": 0},
    )
    s_cat = make_node(
        fresh_id(f"{node.id}_qkv_s", existing), "tensors.concat", tuple(s_parts), attrs={"axis": 0},
    )
    out_nodes.extend((w_cat, s_cat))
    s_swz = swizzle_nvfp4_scales(s_cat, total_n, k // 16, srows, existing, out_nodes)
    g_cat = concat_global_scales(tuple(g_parts), existing, out_nodes)
    body, mm_all = _build_deferred_matmul_body(
        node.id, q_in, psq_in, w_cat, s_swz, g_cat, m, k, srows, existing, float(p["epsilon"]),
    )
    nq, nk, tbl = hq * hd, hk * hd, p["rope_table"]
    sq = make_node(
        fresh_id(f"{node.id}_sq", existing), "tensors.slice", (mm_all,),
        attrs={"axes": (1,), "starts": (0,), "ends": (nq,)},
    )
    sk = make_node(
        fresh_id(f"{node.id}_sk", existing), "tensors.slice", (mm_all,),
        attrs={"axes": (1,), "starts": (nq,), "ends": (nq + nk,)},
    )
    sv = make_node(
        fresh_id(f"{node.id}_sv", existing), "tensors.slice", (mm_all,),
        attrs={"axes": (1,), "starts": (nq + nk,), "ends": (total_n,)},
    )
    rq = make_node(fresh_id(f"{node.id}_rq", existing), "tensors.reshape", (sq,), attrs={"shape": (m, hq, hd)})
    rk = make_node(fresh_id(f"{node.id}_rk", existing), "tensors.reshape", (sk,), attrs={"shape": (m, hk, hd)})
    rv = make_node(fresh_id(f"{node.id}_rv", existing), "tensors.reshape", (sv,), attrs={"shape": (m, hk, hd)})
    roq = make_node(
        fresh_id(f"{node.id}_roq", existing), "nn.rope", (rq, tbl),
        attrs={"interleaved": False, "round_products": False},
    )
    rok = make_node(
        fresh_id(f"{node.id}_rok", existing), "nn.rope", (rk, tbl),
        attrs={"interleaved": False, "round_products": False},
    )
    body.extend((sq, sk, sv, rq, rk, rv, roq, rok))
    if fp8_out:
        oq = make_node(fresh_id(f"{node.id}_oq", existing), "tensors.cast", (roq,), attrs={"dtype": "float8_e4m3fn"})
        ok = make_node(fresh_id(f"{node.id}_ok", existing), "tensors.cast", (rok,), attrs={"dtype": "float8_e4m3fn"})
        ov = make_node(fresh_id(f"{node.id}_ov", existing), "tensors.cast", (rv,), attrs={"dtype": "float8_e4m3fn"})
        body.extend((oq, ok, ov))
    else:
        oq, ok, ov = roq, rok, rv
    fused = _build_region_node(
        fresh_id(f"{node.id}_skinny_qkv", existing),
        (q_in, psq_in, w_cat, s_swz, g_cat, tbl), tuple(body), (oq.id, ok.id, ov.id),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "skinny_qkv_deferred_rope",
            "m": m, "k": k, "head_dim": hd, "num_q_heads": hq, "num_kv_heads": hk,
            "bn": bn, "scale_rows": srows, "psq_groups": k // 32,
            "epsilon": float(p["epsilon"]), "fp8_out": fp8_out,
        },
        metadata=node.metadata,
    )
    outs = tuple(
        make_node(p[k_name].id, "builtin.get_item", (fused,), attrs={"index": idx})
        for idx, k_name in enumerate(("q_out", "k_out", "v_out"))
    )
    for g in outs:
        nmap[g.id] = g
        if fp8_out:
            rewritten[g.id] = g
    out_nodes.extend((fused, *outs))


def emit_split_kv_gqa(
    node: Node, blk: SkinnyBlock,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node], rewritten: dict[str, Node],
) -> None:
    p = blk.payload
    q = rewritten.get(p["q"].id) or nmap[p["q"].id]
    k_n = rewritten.get(p["k"].id) or nmap[p["k"].id]
    v_n = rewritten.get(p["v"].id) or nmap[p["v"].id]
    pk, pv = p["pk"], p["pv"]
    m, hq, d, lp, emit_nvfp4 = int(p["m"]), int(p["hq"]), int(p["d"]), int(p["lp"]), bool(p["emit_nvfp4"])
    body: list[Node] = []
    c_qkv: list[Node] = []
    for lbl, src in (("q", q), ("k", k_n), ("v", v_n)):
        if logical_type(src.type).dtype != DType.BFLOAT16:
            c = make_node(
                fresh_id(f"{node.id}_{lbl}bf", existing), "tensors.cast", (src,), attrs={"dtype": "bfloat16"},
            )
            body.append(c)
            c_qkv.append(c)
        else:
            c_qkv.append(src)
    pk_bf = make_node(fresh_id(f"{node.id}_pkbf", existing), "tensors.cast", (pk,), attrs={"dtype": "bfloat16"})
    pv_bf = make_node(fresh_id(f"{node.id}_pvbf", existing), "tensors.cast", (pv,), attrs={"dtype": "bfloat16"})
    sd = make_node(
        fresh_id(f"{node.id}_sd", existing), "nn.scaled_dot_product_attention",
        (*c_qkv, pk_bf, pv_bf), attrs={"causal": False, "scale": float(p["scale"])},
    )
    body.extend((pk_bf, pv_bf, sd))
    out_ref = sd
    if emit_nvfp4:
        rsh = make_node(
            fresh_id(f"{node.id}_rsh", existing), "tensors.reshape", (sd,), attrs={"shape": (m, hq * d)},
        )
        qn = make_node(fresh_id(f"{node.id}_q", existing), "tensors.quantize", (rsh,), attrs={"encoding": "nvfp4"})
        body.extend((rsh, qn))
        out_ref = qn
    fused = _build_region_node(
        node.id, (q, k_n, v_n, pk, pv), tuple(body), (out_ref.id,),
        pattern="attention_epilogue",
        schedule_hint={
            "fusion_kind": "split_kv_fp8_gqa",
            "m": m, "hq": hq, "d": d, "lp": lp, "scale": float(p["scale"]),
            "fp8_qkv": logical_type(q.type).dtype == DType.FLOAT8_E4M3FN,
            "emit_nvfp4": emit_nvfp4, "out_multiplier": 8.0 if emit_nvfp4 else 0.0,
        },
        metadata=node.metadata,
    )
    nmap[fused.id] = fused
    if emit_nvfp4:
        rewritten[fused.id] = fused
    out_nodes.append(fused)


def emit_skinny_geglu(
    node: Node, blk: SkinnyBlock, prod: SkinnyBlock,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    def_q: dict[str, str], def_psq: dict[str, str], rewritten: dict[str, Node],
) -> None:
    p = blk.payload
    q_in, psq_in = nmap[def_q[prod.anchor_id]], nmap[def_psq[prod.anchor_id]]
    m, k, n, bn, srows = int(p["m"]), int(p["k"]), int(p["n"]), 64, 128
    wgc, wgs, wgg, _, _ = unpack_nvfp4_weight_parts(nmap[p["gate_mm"].inputs[1]], nmap, existing, out_nodes)
    wuc, wus, wug, _, _ = unpack_nvfp4_weight_parts(nmap[p["up_mm"].inputs[1]], nmap, existing, out_nodes)
    w_int = interleave_pair_stride(wgc, wuc, 1, existing, out_nodes)
    s_int = interleave_pair_stride(wgs, wus, 1, existing, out_nodes)
    s_swz = swizzle_nvfp4_scales(s_int, 2 * n, k // 16, srows, existing, out_nodes)
    g_cat = concat_global_scales((wgg, wug), existing, out_nodes)
    body, mm_all = _build_deferred_matmul_body(
        node.id, q_in, psq_in, w_int, s_swz, g_cat, m, k, srows, existing, float(p["epsilon"]),
    )
    rsh = make_node(
        fresh_id(f"{node.id}_ri", existing), "tensors.reshape", (mm_all,), attrs={"shape": (m, n, 2)},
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
    pr = make_node(fresh_id(f"{node.id}_mul", existing), "math.mul", (act_g, su))
    qn = make_node(fresh_id(f"{node.id}_q", existing), "tensors.quantize", (pr,), attrs={"encoding": "nvfp4"})
    body.extend((pr, qn))
    fused = _build_region_node(
        node.id, (q_in, psq_in, w_int, s_swz, g_cat), tuple(body), (qn.id,),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "skinny_geglu_deferred_nvfp4",
            "m": m, "n": n, "k": k, "bn": bn, "scale_rows": srows,
            "psq_groups": k // 32, "epsilon": float(p["epsilon"]), "out_multiplier": 8.0,
        },
        metadata=node.metadata,
    )
    nmap[fused.id] = fused
    rewritten[fused.id] = fused
    out_nodes.append(fused)


def emit_skinny_linear(
    node: Node, blk: SkinnyBlock, handoff: tuple[SkinnyBlock, tuple[Node, ...]] | None,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    def_q: dict[str, str], def_psq: dict[str, str], rewritten: dict[str, Node],
) -> None:
    p = blk.payload
    act = rewritten.get(p["act"].id) or nmap[p["act"].id]
    hidden, gate = nmap[p["hidden"].id], p["gate"]
    m, n, k, bn, srows = int(p["m"]), int(p["n"]), int(p["k"]), 32, 32
    wc, ws, wg, _, _ = unpack_nvfp4_weight_parts(nmap[p["proj"].inputs[1]], nmap, existing, out_nodes)
    s_swz = swizzle_nvfp4_scales(ws, n, k // 16, srows, existing, out_nodes)
    has_q = handoff is not None and handoff[0].kind != "skinny_adarms_dense_euler"
    has_psq = handoff is not None and handoff[0].kind == "skinny_adarms_dense_euler"
    scale = handoff[0].payload["scale"] if has_q else None
    shift = handoff[0].payload["shift"] if has_q else None
    so = float(handoff[0].payload["weight_bias"]) if handoff is not None else 1.0
    dq = make_node(fresh_id(f"{node.id}_dq", existing), "tensors.dequantize", (act,), attrs={"dtype": "bfloat16"})
    dw = make_node(
        fresh_id(f"{node.id}_qw", existing), "tensors.quantize", (wc, s_swz, wg),
        attrs={
            "encoding": "nvfp4", "logical_dtype": "bfloat16", "logical_width": k,
            "scale_block": (1, 16), "dequant_dtype": "bfloat16", "swizzled_scales": True,
            "scale_block_rows": srows,
        },
    )
    mm = make_node(fresh_id(f"{node.id}_mm", existing), "math.matmul", (dq, dw), attrs={"transpose_b": True})
    gb = make_node(fresh_id(f"{node.id}_gb", existing), "tensors.broadcast_to", (gate,), attrs={"shape": (m, n)})
    gm = make_node(fresh_id(f"{node.id}_gm", existing), "math.mul", (mm, gb))
    hid = make_node(fresh_id(f"{node.id}_h", existing), "math.add", (hidden, gm))
    outer = [act, hidden, gate, wc, s_swz, wg] + ([scale, shift] if has_q else [])
    body = [dq, dw, mm, gb, gm, hid]
    if has_q or has_psq:
        dbody, douts = make_deferred_outputs(node.id, hid, scale, shift, m, n, n // bn, so, existing)
        body.extend(dbody)
    else:
        douts = (hid.id,)
    fused = _build_region_node(
        fresh_id(f"{node.id}_skinny_lin", existing), tuple(outer), tuple(body), douts,
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "skinny_linear_gated_residual_deferred",
            "m": m, "n": n, "k": k, "bn": bn, "scale_rows": srows, "psq_groups": n // bn,
            "static_multiplier": 8.0, "scale_offset": so,
            "has_q_handoff": has_q, "has_psq_only": has_psq,
        },
        metadata=node.metadata,
    )
    if len(douts) == 1:
        fused = replace(fused, id=node.id)
        nmap[fused.id] = fused
        out_nodes.append(fused)
    elif has_q:
        gh = make_node(node.id, "builtin.get_item", (fused,), attrs={"index": 0})
        gq = make_node(fresh_id(f"{node.id}_dq", existing), "builtin.get_item", (fused,), attrs={"index": 1})
        gp = make_node(fresh_id(f"{node.id}_psq", existing), "builtin.get_item", (fused,), attrs={"index": 2})
        def_q[node.id], def_psq[node.id] = gq.id, gp.id
        nmap[gh.id], nmap[gq.id], nmap[gp.id] = gh, gq, gp
        out_nodes.extend((fused, gh, gq, gp))
    else:
        gh = make_node(node.id, "builtin.get_item", (fused,), attrs={"index": 0})
        gp = make_node(fresh_id(f"{node.id}_psq", existing), "builtin.get_item", (fused,), attrs={"index": 1})
        def_psq[node.id] = gp.id
        nmap[gh.id], nmap[gp.id] = gh, gp
        out_nodes.extend((fused, gh, gp))


def emit_skinny_euler(
    node: Node, blk: SkinnyBlock, prod: SkinnyBlock | None,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node], def_psq: dict[str, str],
) -> None:
    p = blk.payload
    x, scale, shift, w, action = nmap[p["x"].id], p["scale"], p["shift"], p["weight"], p["action"]
    m, n, k, dt = int(p["m"]), int(p["n"]), int(p["k"]), float(p["dt"])
    bias = materialize_1d_bias(p["bias"], bool(p["bias_needs_slice"]), n, existing, out_nodes)
    psq_in = nmap[def_psq[prod.anchor_id]] if prod is not None and prod.anchor_id in def_psq else None
    cx = make_node(fresh_id(f"{node.id}_cx", existing), "tensors.cast", (x,), attrs={"dtype": "float32"})
    cs = make_node(fresh_id(f"{node.id}_cs", existing), "tensors.cast", (scale,), attrs={"dtype": "float32"})
    rn = make_node(
        fresh_id(f"{node.id}_rn", existing), "nn.rms_norm", (cx, cs),
        attrs={"epsilon": float(p["epsilon"]), "weight_bias": float(p["weight_bias"])},
    )
    rb = make_node(fresh_id(f"{node.id}_rb", existing), "tensors.cast", (rn,), attrs={"dtype": "bfloat16"})
    shb = make_node(
        fresh_id(f"{node.id}_shb", existing), "tensors.broadcast_to", (shift,), attrs={"shape": (m, k)},
    )
    ad = make_node(fresh_id(f"{node.id}_ad", existing), "math.add", (rb, shb))
    mm = make_node(fresh_id(f"{node.id}_mm", existing), "math.matmul", (ad, w), attrs={"transpose_b": True})
    bb = make_node(
        fresh_id(f"{node.id}_bb", existing), "tensors.broadcast_to", (bias,), attrs={"shape": (m, n)},
    )
    ma = make_node(fresh_id(f"{node.id}_ma", existing), "math.add", (mm, bb))
    vf = make_node(fresh_id(f"{node.id}_vf", existing), "tensors.cast", (ma,), attrs={"dtype": "float32"})
    sc = make_node(fresh_id(f"{node.id}_sc", existing), "math.scale", (vf,), attrs={"scale": dt})
    nx = make_node(fresh_id(f"{node.id}_nx", existing), "math.add", (action, sc))
    outer = [x, scale, shift, w, bias, action]
    body = [cx, cs, rn, rb, shb, ad, mm, bb, ma, vf, sc, nx]
    out_ref = nx
    if psq_in is not None:
        outer.append(psq_in)
        pr = make_node(
            fresh_id(f"{node.id}_pr", existing), "math.reduce_sum", (psq_in,),
            attrs={"axes": (1,), "keep_dims": True},
        )
        pb = make_node(
            fresh_id(f"{node.id}_pb", existing), "tensors.broadcast_to", (pr,), attrs={"shape": (m, n)},
        )
        pz = make_node(fresh_id(f"{node.id}_pz", existing), "math.scale", (pb,), attrs={"scale": 0.0})
        out_ref = make_node(fresh_id(f"{node.id}_nx2", existing), "math.add", (nx, pz))
        body.extend((pr, pb, pz, out_ref))
    fused = _build_region_node(
        node.id, tuple(outer), tuple(body), (out_ref.id,),
        pattern="matmul_epilogue",
        schedule_hint={
            "fusion_kind": "skinny_adarms_dense_euler",
            "m": m, "n": n, "k": k, "dt": dt,
            "epsilon": float(p["epsilon"]), "scale_offset": float(p["weight_bias"]),
            "psq_groups": (k // 32) if psq_in is not None else 0,
        },
        metadata=node.metadata,
    )
    nmap[fused.id] = fused
    out_nodes.append(fused)


__all__ = [
    "emit_skinny_dense", "emit_skinny_euler", "emit_skinny_geglu",
    "emit_skinny_linear", "emit_skinny_qkv", "emit_split_kv_gqa", "make_deferred_outputs",
]
