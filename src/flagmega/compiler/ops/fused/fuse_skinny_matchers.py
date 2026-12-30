# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural high-level IR matchers for SM120 Skinny-M (1 <= M <= 15) NVFP4 and Split-KV GQA blocks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.compiler.ops.fused.pack_nvfp4_weights import (
    extract_1d_bias,
    extract_splat_scalar,
    fixed_shape,
    is_nvfp4_weight,
    pre_op_chain,
    unpack_adarms,
    unpack_add,
    unpack_gelu_tanh,
)
from flagmega.ir.core.model import DType, Node, QuantizedTensorType, logical_type
from flagmega.ir.fusion.op_fusion import has_ops


@dataclass(frozen=True)
class SkinnyBlock:
    kind: str
    anchor_id: str
    output_ids: tuple[str, ...]
    dead_ids: tuple[str, ...]
    payload: dict[str, object]


def match_skinny_qkv(
    adarms_parts,
    members: list[Node],
    nmap: Mapping[str, Node],
    users: Mapping[str, list[Node]],
    uses: Counter[str],
    protected: set[str],
    pos: Mapping[str, int],
) -> SkinnyBlock | None:
    if len(members) != 3:
        return None
    x, scale, shift, eps, wbias, adarms_dead = adarms_parts
    x_shape = fixed_shape(x.type)
    if x_shape is None or len(x_shape) != 2 or not (1 <= x_shape[0] <= 15) or x_shape[1] % 128 != 0:
        return None
    m, k = x_shape
    rot_items: list[tuple[Node, Node, Node, int, int, Node]] = []
    unrot_items: list[tuple[Node, Node, int, int]] = []
    for mm in members:
        if mm.id in protected or uses[mm.id] != 1 or fixed_shape(mm.type) is None:
            return None
        rsh = users[mm.id][0]
        if rsh.op != "tensors.reshape" or has_ops(rsh.attrs) or rsh.id in protected:
            return None
        rsh_shape = fixed_shape(rsh.type)
        if rsh_shape is None or len(rsh_shape) != 3 or rsh_shape[0] != m or rsh_shape[2] % 64 != 0:
            return None
        _, heads, hd = rsh_shape
        rsh_users = users[rsh.id]
        if len(rsh_users) == 1 and rsh_users[0].op == "nn.rope" and not has_ops(rsh_users[0].attrs):
            rp = rsh_users[0]
            if rp.attrs.get("interleaved") or rp.attrs.get("round_products"):
                return None
            rot_items.append((mm, rsh, rp, heads, hd, nmap[rp.inputs[1]]))
        else:
            unrot_items.append((mm, rsh, heads, hd))
    if len(rot_items) != 2 or len(unrot_items) != 1:
        return None
    rot_items.sort(key=lambda item: -item[3])
    q_mm, q_rsh, q_rp, hq, hd_q, tbl_q = rot_items[0]
    k_mm, k_rsh, k_rp, hk, hd_k, tbl_k = rot_items[1]
    v_mm, v_rsh, hv, hd_v = unrot_items[0]
    if hd_q != hd_k or hd_q != hd_v or hk != hv or tbl_q.id != tbl_k.id or hk != 1:
        return None
    anchor = max((q_rp, k_rp, v_rsh), key=lambda n: pos[n.id])
    if pos[tbl_q.id] >= pos[anchor.id]:
        return None
    fp8_out, sdpa_id = False, None
    if (
        q_rp.id not in protected and k_rp.id not in protected and v_rsh.id not in protected
        and len(users[q_rp.id]) == 1 and len(users[k_rp.id]) == 1 and len(users[v_rsh.id]) == 1
        and users[q_rp.id][0].id == users[k_rp.id][0].id == users[v_rsh.id][0].id
    ):
        sdpa = users[q_rp.id][0]
        if (
            sdpa.op == "nn.scaled_dot_product_attention"
            and not sdpa.attrs.get("causal")
            and sdpa.attrs.get("precision") == "fp8"
            and len(sdpa.inputs) == 5
        ):
            pk, pv = nmap[sdpa.inputs[3]], nmap[sdpa.inputs[4]]
            if (
                pk.op == "tensors.cast" and pv.op == "tensors.cast"
                and logical_type(nmap[pk.inputs[0]].type).dtype == DType.FLOAT8_E4M3FN
                and logical_type(nmap[pv.inputs[0]].type).dtype == DType.FLOAT8_E4M3FN
            ):
                fp8_out, sdpa_id = True, sdpa.id
    dead = (*adarms_dead, q_mm.id, q_rsh.id, k_mm.id, k_rsh.id, v_mm.id)
    return SkinnyBlock(
        kind="skinny_qkv_deferred_rope",
        anchor_id=anchor.id,
        output_ids=(q_rp.id, k_rp.id, v_rsh.id),
        dead_ids=dead,
        payload={
            "x": x, "scale": scale, "shift": shift, "rope_table": tbl_q,
            "q_mm": q_mm, "k_mm": k_mm, "v_mm": v_mm,
            "q_out": q_rp, "k_out": k_rp, "v_out": v_rsh,
            "m": m, "k": k, "hq": hq, "hk": hk, "head_dim": hd_q,
            "epsilon": eps, "weight_bias": wbias,
            "fp8_out": fp8_out, "sdpa_id": sdpa_id,
        },
    )


def match_skinny_geglu(
    mul_node: Node,
    nmap: Mapping[str, Node],
    users: Mapping[str, list[Node]],
    uses: Counter[str],
    protected: set[str],
) -> SkinnyBlock | None:
    if mul_node.op != "math.mul" or has_ops(mul_node.attrs) or mul_node.id in protected or uses[mul_node.id] != 1:
        return None
    consumer = users[mul_node.id][0]
    if consumer.op != "math.matmul" or not is_nvfp4_weight(nmap[consumer.inputs[1]], nmap):
        return None
    a, b = nmap[mul_node.inputs[0]], nmap[mul_node.inputs[1]]
    for cand_gelu, cand_up in ((a, b), (b, a)):
        if uses[cand_gelu.id] != 1 or uses[cand_up.id] != 1:
            continue
        if (
            cand_up.op != "math.matmul" or has_ops(cand_up.attrs) or not cand_up.attrs.get("transpose_b")
            or not is_nvfp4_weight(nmap[cand_up.inputs[1]], nmap)
        ):
            continue
        gelu_parts = unpack_gelu_tanh(cand_gelu, nmap, uses, protected)
        if gelu_parts is None:
            continue
        gate_f32, gelu_dead = gelu_parts
        gelu_dead_set = set(gelu_dead)
        gate_mm, extra_dead = gate_f32, []
        if (
            gate_mm.op == "tensors.cast"
            and not has_ops(gate_mm.attrs)
            and gate_mm.id not in protected
            and all(u.id in gelu_dead_set for u in users[gate_mm.id])
        ):
            extra_dead.append(gate_mm.id)
            gate_mm = nmap[gate_mm.inputs[0]]
        if uses[gate_mm.id] != 1 and not all(u.id in gelu_dead_set for u in users[gate_mm.id]):
            continue
        if (
            gate_mm.op != "math.matmul" or has_ops(gate_mm.attrs) or not gate_mm.attrs.get("transpose_b")
            or not is_nvfp4_weight(nmap[gate_mm.inputs[1]], nmap)
            or gate_mm.inputs[0] != cand_up.inputs[0]
            or fixed_shape(gate_mm.type) != fixed_shape(cand_up.type)
        ):
            continue
        adarms_node = nmap[gate_mm.inputs[0]]
        if {u.id for u in users[adarms_node.id]} != {gate_mm.id, cand_up.id}:
            continue
        adarms_parts = unpack_adarms(adarms_node, nmap, uses, protected)
        if adarms_parts is None:
            continue
        x, scale, shift, eps, wbias, adarms_dead = adarms_parts
        x_shape, out_shape = fixed_shape(x.type), fixed_shape(mul_node.type)
        if (
            x_shape is None or out_shape is None or len(x_shape) != 2 or len(out_shape) != 2
            or not (1 <= x_shape[0] <= 15) or x_shape[1] % 128 != 0 or out_shape[1] % 64 != 0
        ):
            continue
        dead = (*adarms_dead, gate_mm.id, cand_up.id, *extra_dead, *gelu_dead)
        return SkinnyBlock(
            kind="skinny_geglu_deferred_nvfp4",
            anchor_id=mul_node.id,
            output_ids=(mul_node.id,),
            dead_ids=dead,
            payload={
                "x": x, "scale": scale, "shift": shift,
                "gate_mm": gate_mm, "up_mm": cand_up, "out_node": mul_node,
                "m": x_shape[0], "k": x_shape[1], "n": out_shape[1],
                "epsilon": eps, "weight_bias": wbias,
            },
        )
    return None


def match_skinny_gated_linear(
    node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> SkinnyBlock | None:
    add_parts = unpack_add(node, nmap, uses, protected)
    if add_parts is None:
        return None
    a, b, add_dead = add_parts
    out_shape = fixed_shape(node.type)
    if (
        out_shape is None or len(out_shape) != 2 or not (1 <= out_shape[0] <= 15)
        or out_shape[1] % 32 != 0 or logical_type(node.type).dtype != DType.BFLOAT16
    ):
        return None
    m, n = out_shape
    for hidden, mul in ((a, b), (b, a)):
        if mul.op != "math.mul" or has_ops(mul.attrs) or uses[mul.id] != 1 or mul.id in protected:
            continue
        m0, m1 = nmap[mul.inputs[0]], nmap[mul.inputs[1]]
        for proj, gb in ((m0, m1), (m1, m0)):
            if (
                proj.op != "math.matmul" or has_ops(proj.attrs) or not proj.attrs.get("transpose_b")
                or uses[proj.id] != 1 or proj.id in protected
                or not is_nvfp4_weight(nmap[proj.inputs[1]], nmap)
                or gb.op != "tensors.broadcast_to" or has_ops(gb.attrs)
            ):
                continue
            gate = nmap[gb.inputs[0]]
            if fixed_shape(gate.type) != (n,) or logical_type(gate.type).dtype != DType.BFLOAT16:
                continue
            act = nmap[proj.inputs[0]]
            act_shape = fixed_shape(act.type)
            if act_shape is None or len(act_shape) != 2 or act_shape[0] != m or act_shape[1] % 128 != 0:
                continue
            dead = [*add_dead, mul.id, proj.id]
            if uses[gb.id] == 1 and gb.id not in protected:
                dead.append(gb.id)
            return SkinnyBlock(
                kind="skinny_linear_gated_residual_deferred",
                anchor_id=node.id,
                output_ids=(node.id,),
                dead_ids=tuple(dead),
                payload={
                    "hidden": hidden, "gate": gate, "act": act, "proj": proj,
                    "out_node": node, "m": m, "n": n, "k": act_shape[1],
                },
            )
    return None


def match_skinny_dense_input(
    node: Node,
    nmap: Mapping[str, Node],
    recipes: Mapping[str, tuple[Node, ...]],
    uses: Counter[str],
    protected: set[str],
) -> SkinnyBlock | None:
    add_parts = unpack_add(node, nmap, uses, protected)
    if add_parts is None:
        return None
    a, b, add_dead = add_parts
    out_shape = fixed_shape(node.type)
    if (
        out_shape is None or len(out_shape) != 2 or not (1 <= out_shape[0] <= 15)
        or out_shape[1] % 64 != 0 or logical_type(node.type).dtype != DType.BFLOAT16
    ):
        return None
    m, n = out_shape
    for mm, bias_cand in ((a, b), (b, a)):
        if (
            mm.op != "math.matmul" or has_ops(mm.attrs) or not mm.attrs.get("transpose_b")
            or uses[mm.id] != 1 or mm.id in protected
        ):
            continue
        w = nmap[mm.inputs[1]]
        if isinstance(w.type, QuantizedTensorType) or logical_type(w.type).dtype != DType.BFLOAT16:
            continue
        bparts = extract_1d_bias(bias_cand, n, nmap, recipes)
        if bparts is None:
            continue
        bias, bias_needs_slice = bparts
        cast_in = nmap[mm.inputs[0]]
        if cast_in.op != "tensors.cast" or has_ops(cast_in.attrs) or uses[cast_in.id] != 1 or cast_in.id in protected:
            continue
        x = nmap[cast_in.inputs[0]]
        x_shape = fixed_shape(x.type)
        if (
            x_shape is None or len(x_shape) != 2 or logical_type(x.type).dtype != DType.FLOAT32
            or x_shape[0] != m or x_shape[1] not in (16, 32, 64, 128)
        ):
            continue
        return SkinnyBlock(
            kind="skinny_dense_deferred_nvfp4",
            anchor_id=node.id,
            output_ids=(node.id,),
            dead_ids=(*add_dead, mm.id, cast_in.id),
            payload={
                "action": x, "weight": w, "bias": bias, "bias_needs_slice": bias_needs_slice,
                "out_node": node, "m": m, "n": n, "k": x_shape[1],
            },
        )
    return None


def match_skinny_euler(
    node: Node,
    nmap: Mapping[str, Node],
    recipes: Mapping[str, tuple[Node, ...]],
    uses: Counter[str],
    protected: set[str],
) -> SkinnyBlock | None:
    add_parts = unpack_add(node, nmap, uses, protected)
    if add_parts is None:
        return None
    a, b, add_dead = add_parts
    out_shape = fixed_shape(node.type)
    if (
        out_shape is None or len(out_shape) != 2 or not (1 <= out_shape[0] <= 15)
        or out_shape[1] not in (16, 32, 64, 128)
        or logical_type(node.type).dtype != DType.FLOAT32
    ):
        return None
    m, n = out_shape
    for action, mul in ((a, b), (b, a)):
        if mul.op != "math.mul" or mul.attrs.get("post_ops") or uses[mul.id] != 1 or mul.id in protected:
            continue
        pre = mul.attrs.get("pre_ops") or {}
        for vel_idx, dt_idx in ((0, 1), (1, 0)):
            dt_val = extract_splat_scalar(nmap[mul.inputs[dt_idx]], nmap, recipes)
            if dt_val is None:
                continue
            slot = "lhs" if vel_idx == 0 else "rhs"
            vel_node = nmap[mul.inputs[vel_idx]]
            extra_dead: list[str] = []
            if slot in pre:
                chain = pre_op_chain(mul, slot)
                if len(chain) != 1 or chain[0].op != "tensors.cast":
                    continue
                bias_add = vel_node
            elif vel_node.op == "tensors.cast" and not has_ops(vel_node.attrs) and uses[vel_node.id] == 1:
                extra_dead.append(vel_node.id)
                bias_add = nmap[vel_node.inputs[0]]
            else:
                continue
            badd = unpack_add(bias_add, nmap, uses, protected)
            if badd is None:
                continue
            ba0, ba1, badd_dead = badd
            for mm, bc in ((ba0, ba1), (ba1, ba0)):
                if (
                    mm.op != "math.matmul" or has_ops(mm.attrs) or not mm.attrs.get("transpose_b")
                    or uses[mm.id] != 1 or mm.id in protected
                ):
                    continue
                w = nmap[mm.inputs[1]]
                if isinstance(w.type, QuantizedTensorType) or logical_type(w.type).dtype != DType.BFLOAT16:
                    continue
                bparts = extract_1d_bias(bc, n, nmap, recipes)
                if bparts is None:
                    continue
                bias, bias_needs_slice = bparts
                adarms_node = nmap[mm.inputs[0]]
                if uses[adarms_node.id] != 1:
                    continue
                adarms_parts = unpack_adarms(adarms_node, nmap, uses, protected)
                if adarms_parts is None:
                    continue
                x, scale, shift, eps, wbias, adarms_dead = adarms_parts
                x_shape = fixed_shape(x.type)
                if (
                    x_shape is None or len(x_shape) != 2 or x_shape[0] != m
                    or x_shape[1] < 64 or (x_shape[1] & (x_shape[1] - 1)) != 0
                ):
                    continue
                dead = (*add_dead, mul.id, *extra_dead, bias_add.id, *badd_dead, mm.id, *adarms_dead)
                return SkinnyBlock(
                    kind="skinny_adarms_dense_euler",
                    anchor_id=node.id,
                    output_ids=(node.id,),
                    dead_ids=dead,
                    payload={
                        "x": x, "scale": scale, "shift": shift,
                        "weight": w, "bias": bias, "bias_needs_slice": bias_needs_slice,
                        "action": action, "out_node": node,
                        "m": m, "n": n, "k": x_shape[1],
                        "dt": dt_val, "epsilon": eps, "weight_bias": wbias,
                    },
                )
    return None


def match_split_kv_sdpa(
    sdpa: Node,
    nmap: Mapping[str, Node],
    users: Mapping[str, list[Node]],
    uses: Counter[str],
    protected: set[str],
    o_proj_ids: set[str],
) -> SkinnyBlock | None:
    if (
        sdpa.op != "nn.scaled_dot_product_attention" or has_ops(sdpa.attrs)
        or sdpa.attrs.get("causal") or len(sdpa.inputs) != 5 or sdpa.id in protected
    ):
        return None
    q, k, v, pk_c, pv_c = (nmap[i] for i in sdpa.inputs)
    q_s, k_s, v_s = fixed_shape(q.type), fixed_shape(k.type), fixed_shape(v.type)
    pk_s, pv_s = fixed_shape(pk_c.type), fixed_shape(pv_c.type)
    if not (q_s and k_s and v_s and pk_s and pv_s) or len(q_s) != 3 or len(pk_s) != 3:
        return None
    m, hq, d = q_s
    lp = pk_s[0]
    if (
        not (1 <= m <= 16) or k_s != (m, 1, d) or v_s != (m, 1, d)
        or pv_s != (lp, 1, d) or pk_s[1:] != (1, d)
        or lp < 64 or d < 64 or (d & (d - 1)) != 0 or m * hq < 16
    ):
        return None
    if not (
        pk_c.op == "tensors.cast" and pv_c.op == "tensors.cast"
        and pk_c.id not in protected and pv_c.id not in protected
        and uses[pk_c.id] == 1 and uses[pv_c.id] == 1
        and logical_type(nmap[pk_c.inputs[0]].type).dtype == DType.FLOAT8_E4M3FN
        and logical_type(nmap[pv_c.inputs[0]].type).dtype == DType.FLOAT8_E4M3FN
    ):
        return None
    pk_fp8, pv_fp8 = nmap[pk_c.inputs[0]], nmap[pv_c.inputs[0]]
    emit_nvfp4, out_node = False, sdpa
    dead: list[str] = [pk_c.id, pv_c.id]
    if uses[sdpa.id] == 1:
        rsh = users[sdpa.id][0]
        if (
            rsh.id not in protected and rsh.op == "tensors.reshape" and not has_ops(rsh.attrs)
            and fixed_shape(rsh.type) == (m, hq * d)
            and uses[rsh.id] == 1 and users[rsh.id][0].id in o_proj_ids
        ):
            emit_nvfp4, out_node = True, rsh
            dead.append(sdpa.id)
    return SkinnyBlock(
        kind="split_kv_fp8_gqa",
        anchor_id=out_node.id,
        output_ids=(out_node.id,),
        dead_ids=tuple(dead),
        payload={
            "sdpa": sdpa, "out_node": out_node,
            "q": q, "k": k, "v": v, "pk": pk_fp8, "pv": pv_fp8,
            "m": m, "hq": hq, "d": d, "lp": lp,
            "scale": float(sdpa.attrs.get("scale", d ** -0.5)),
            "emit_nvfp4": emit_nvfp4,
        },
    )


__all__ = [
    "SkinnyBlock",
    "match_skinny_dense_input",
    "match_skinny_euler",
    "match_skinny_gated_linear",
    "match_skinny_geglu",
    "match_skinny_qkv",
    "match_split_kv_sdpa",
]
