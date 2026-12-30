# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural high-level IR matchers for SM120 NVFP4-5D (128 < M <= 640) transformer blocks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from flagmega.compiler.ops.fused.pack_nvfp4_weights import (
    extract_1d_bias,
    fixed_shape,
    is_nvfp4_weight,
    post_op_chain,
    unpack_add,
    unpack_gelu_tanh,
)
from flagmega.ir.core.model import DType, Node, logical_type
from flagmega.ir.fusion.op_fusion import has_ops

MIN_5D_ROWS = 129
MAX_5D_ROWS = 640


@dataclass(frozen=True)
class PrefixBlock:
    kind: str
    anchor_id: str
    output_ids: tuple[str, ...]
    dead_ids: tuple[str, ...]
    payload: dict[str, object]


def is_5d_nvfp4_matmul(node: Node, nmap: Mapping[str, Node]) -> tuple[int, int, int] | None:
    if (
        node.op != "math.matmul" or has_ops(node.attrs)
        or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
        or not is_nvfp4_weight(nmap[node.inputs[1]], nmap)
    ):
        return None
    lhs_s = fixed_shape(nmap[node.inputs[0]].type)
    out_s = fixed_shape(node.type)
    if lhs_s is None or out_s is None or len(lhs_s) != 2 or len(out_s) != 2:
        return None
    m, k = lhs_s
    _, n = out_s
    if not (MIN_5D_ROWS <= m <= MAX_5D_ROWS) or k % 128 != 0 or n % 128 != 0:
        return None
    if logical_type(nmap[node.inputs[0]].type).dtype != DType.BFLOAT16:
        return None
    return m, n, k


def _extract_bias_user(
    mm: Node, n: int, nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
    users: Mapping[str, list[Node]], uses: Counter[str], protected: set[str],
    *, allow_f32_post: bool = False,
) -> tuple[Node, Node, bool, tuple[str, ...], bool] | None:
    """If ``mm`` is single-use into ``mm + broadcast(bias_1d)``, return ``(add, bias, slice, dead, f32_post)``."""
    if uses[mm.id] != 1 or mm.id in protected:
        return None
    user = users[mm.id][0]
    f32_post = False
    add_parts = unpack_add(user, nmap, uses, protected)
    if add_parts is None and allow_f32_post and user.op == "math.add" and not user.attrs.get("pre_ops"):
        post = post_op_chain(user)
        if len(post) == 1 and post[0].op == "tensors.cast" and logical_type(user.type).dtype == DType.FLOAT32:
            add_parts = (nmap[user.inputs[0]], nmap[user.inputs[1]], ())
            f32_post = True
    if add_parts is None:
        return None
    a, b, add_dead = add_parts
    other = b if a.id == mm.id else a
    bparts = extract_1d_bias(other, n, nmap, recipes)
    if bparts is None:
        return None
    bias, needs_slice = bparts
    dead = [*add_dead, mm.id]
    if other.id != bias.id and uses[other.id] == 1 and other.id not in protected:
        dead.append(other.id)
    return user, bias, needs_slice, tuple(dead), f32_post


def _match_qkv_rotary_member(
    mm: Node, m: int, nmap: Mapping[str, Node], users: Mapping[str, list[Node]],
    uses: Counter[str], protected: set[str],
):
    """Inspect a single Q/K/V sibling for ``reshape(M, H, D) -> [rope] -> [bf16/fp8]``."""
    if uses[mm.id] != 1 or mm.id in protected:
        return None
    rsh = users[mm.id][0]
    if rsh.op != "tensors.reshape" or has_ops(rsh.attrs) or rsh.id in protected:
        return None
    rsh_s = fixed_shape(rsh.type)
    if rsh_s is None or len(rsh_s) != 3 or rsh_s[0] != m or rsh_s[2] % 64 != 0:
        return None
    _, heads, hd = rsh_s
    rsh_users = users[rsh.id]
    rotated = False
    table: Node | None = None
    dead: list[str] = [mm.id]
    cur = rsh
    if len(rsh_users) == 1 and rsh_users[0].op == "nn.rope" and not has_ops(rsh_users[0].attrs):
        rp = rsh_users[0]
        if rp.attrs.get("interleaved") or rp.attrs.get("round_products"):
            return None
        tbl = nmap[rp.inputs[1]]
        if hd % 128 != 0 or fixed_shape(tbl.type) != (m, 2, hd // 2):
            return None
        rotated = True
        table = tbl
        dead.append(rsh.id)
        cur = rp
    cur_users = users[cur.id]
    fp8_casts = [
        u for u in cur_users
        if u.op == "tensors.cast" and not has_ops(u.attrs) and logical_type(u.type).dtype == DType.FLOAT8_E4M3FN
    ]
    bf16_users = [u for u in cur_users if u not in fp8_casts]
    if len(fp8_casts) > 1:
        return None
    fp8_node = fp8_casts[0] if fp8_casts else None
    if fp8_node is not None and not bf16_users and cur.id not in protected:
        mode = 1  # FP8 only
        dead.append(cur.id)
    elif fp8_node is not None:
        mode = 2  # Both BF16 and FP8
    else:
        mode = 0  # BF16 only
    return {
        "mm": mm, "bf16_out": None if mode == 1 else cur, "fp8_out": fp8_node,
        "rotated": rotated, "table": table, "heads": heads, "head_dim": hd,
        "mode": mode, "dead": tuple(dead),
    }


def _qkv_creates_cycle(
    outs: tuple[Node, ...],
    anchor: Node,
    required_inputs: set[str],
    users: Mapping[str, list[Node]],
    pos: Mapping[str, int],
) -> bool:
    anchor_pos = pos[anchor.id]
    out_ids = {o.id for o in outs}
    seen: set[str] = set()
    stack = [u for o in outs for u in users[o.id] if u.id not in out_ids and pos[u.id] <= anchor_pos]
    while stack:
        cur = stack.pop()
        if cur.id in seen:
            continue
        if cur.id in required_inputs:
            return True
        seen.add(cur.id)
        for u in users[cur.id]:
            if pos[u.id] <= anchor_pos:
                stack.append(u)
    return False


def match_qkv_5d(
    lhs: Node, members: list[Node],
    nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
    users: Mapping[str, list[Node]], uses: Counter[str], protected: set[str], pos: Mapping[str, int],
) -> PrefixBlock | None:
    if len(members) not in (2, 3):
        return None
    dims = [is_5d_nvfp4_matmul(mm, nmap) for mm in members]
    if any(d is None for d in dims):
        return None
    m, _, k = dims[0]
    # Case 1: 3 biased siblings without RoPE (e.g. ViT Q/K/V).
    if len(members) == 3:
        biased = [
            _extract_bias_user(mm, d[1], nmap, recipes, users, uses, protected)
            for mm, d in zip(members, dims, strict=True)
        ]
        if all(b is not None for b in biased):
            ordered = sorted(zip(members, dims, biased, strict=True), key=lambda item: pos[item[0].id])
            m_list = tuple(item[0] for item in ordered)
            widths = tuple(item[1][1] for item in ordered)
            outs = tuple(item[2][0] for item in ordered)
            biases = tuple((item[2][1], item[2][2]) for item in ordered)
            dead = tuple(d for item in ordered for d in item[2][3])
            anchor = max(outs, key=lambda n: pos[n.id])
            req_inputs = {lhs.id, *(mm.inputs[1] for mm in m_list), *(b[0].id for b in biases)}
            if _qkv_creates_cycle(outs, anchor, req_inputs, users, pos):
                return None
            return PrefixBlock(
                kind="nvfp4_qkv",
                anchor_id=anchor.id,
                output_ids=tuple(o.id for o in outs),
                dead_ids=dead,
                payload={
                    "x": lhs, "members": m_list, "widths": widths, "m": m, "k": k,
                    "has_bias": True, "biases": biases, "rope_table": None,
                    "head_dim": 0, "rot_flags": (False, False, False),
                    "modes": (0, 0, 0), "bf16_outs": outs, "fp8_outs": (None, None, None),
                },
            )
    # Case 2: 2 or 3 unbiased siblings with RoPE on len-1 siblings (e.g. Gemma QKV or layer-17 KV).
    info = [_match_qkv_rotary_member(mm, m, nmap, users, uses, protected) for mm in members]
    if any(item is None for item in info):
        return None
    head_dims = {item["head_dim"] for item in info}
    tables = {item["table"].id for item in info if item["table"] is not None}
    rot_count = sum(1 for item in info if item["rotated"])
    if len(head_dims) != 1 or len(tables) != 1 or rot_count != len(members) - 1:
        return None
    hd = next(iter(head_dims))
    if hd % 128 != 0 or any(d[1] % hd != 0 for d in dims):
        return None
    info.sort(key=lambda item: (not item["rotated"], -item["heads"], pos[item["mm"].id]))
    tbl = next(item["table"] for item in info if item["table"] is not None)
    if fixed_shape(tbl.type) != (m, 2, hd // 2):
        return None
    all_outs = [o for item in info for o in (item["bf16_out"], item["fp8_out"]) if o is not None]
    anchor = max(all_outs, key=lambda n: pos[n.id])
    if pos[tbl.id] >= pos[anchor.id]:
        return None
    req_inputs = {lhs.id, tbl.id, *(item["mm"].inputs[1] for item in info)}
    if _qkv_creates_cycle(tuple(all_outs), anchor, req_inputs, users, pos):
        return None
    widths = tuple(fixed_shape(item["mm"].type)[1] for item in info)
    dead = tuple(d for item in info for d in item["dead"])
    return PrefixBlock(
        kind="nvfp4_qkv",
        anchor_id=anchor.id,
        output_ids=tuple(o.id for o in all_outs),
        dead_ids=dead,
        payload={
            "x": lhs, "members": tuple(item["mm"] for item in info),
            "widths": widths, "m": m, "k": k, "has_bias": False, "biases": (),
            "rope_table": tbl, "head_dim": hd,
            "rot_flags": tuple(bool(item["rotated"]) for item in info),
            "modes": tuple(int(item["mode"]) for item in info),
            "bf16_outs": tuple(item["bf16_out"] for item in info),
            "fp8_outs": tuple(item["fp8_out"] for item in info),
        },
    )


def match_geglu_5d(
    mul_node: Node, nmap: Mapping[str, Node], users: Mapping[str, list[Node]],
    uses: Counter[str], protected: set[str],
) -> PrefixBlock | None:
    if mul_node.op != "math.mul" or has_ops(mul_node.attrs) or mul_node.id in protected:
        return None
    a, b = nmap[mul_node.inputs[0]], nmap[mul_node.inputs[1]]
    for cand_gelu, cand_up in ((a, b), (b, a)):
        if uses[cand_gelu.id] != 1 or uses[cand_up.id] != 1:
            continue
        up_dims = is_5d_nvfp4_matmul(cand_up, nmap)
        if up_dims is None:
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
        gate_dims = is_5d_nvfp4_matmul(gate_mm, nmap)
        if gate_dims != up_dims or gate_mm.inputs[0] != cand_up.inputs[0]:
            continue
        m, n, k = gate_dims
        emit_nvfp4 = (
            uses[mul_node.id] == 1
            and is_5d_nvfp4_matmul(users[mul_node.id][0], nmap) is not None
        )
        dead = (gate_mm.id, cand_up.id, *extra_dead, *gelu_dead)
        return PrefixBlock(
            kind="nvfp4_geglu",
            anchor_id=mul_node.id,
            output_ids=(mul_node.id,),
            dead_ids=dead,
            payload={
                "x": nmap[gate_mm.inputs[0]], "gate_mm": gate_mm, "up_mm": cand_up,
                "out_node": mul_node, "m": m, "n": n, "k": k, "emit_nvfp4": emit_nvfp4,
            },
        )
    return None


def match_linear_5d(
    mm: Node, nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
    users: Mapping[str, list[Node]], uses: Counter[str], protected: set[str], pos: Mapping[str, int],
) -> PrefixBlock | None:
    dims = is_5d_nvfp4_matmul(mm, nmap)
    if dims is None:
        return None
    m, n, k = dims
    cur = mm
    dead: list[str] = []
    bias: Node | None = None
    bias_needs_slice = False
    gelu = False
    residual: Node | None = None

    b_info = _extract_bias_user(cur, n, nmap, recipes, users, uses, protected, allow_f32_post=True)
    f32_bias = False
    if b_info is not None:
        cur, bias, bias_needs_slice, b_dead, f32_bias = b_info
        dead.extend(b_dead)

    # Check optional expanded GeLU(tanh) after matmul (+ optional bias).
    c_user: Node | None = None
    extra_c_dead: list[str] = []
    if f32_bias and cur.id not in protected:
        c_user = cur
    elif uses[cur.id] == 1 and cur.id not in protected:
        u0 = users[cur.id][0]
        if u0.op == "tensors.cast" and not has_ops(u0.attrs) and logical_type(u0.type).dtype == DType.FLOAT32:
            c_user = u0
            extra_c_dead = [cur.id]
    if c_user is not None:
        for cand in users[c_user.id]:
            if cand.op == "math.mul":
                tail = cand
                if uses[cand.id] == 1 and users[cand.id][0].op == "tensors.cast":
                    tail = users[cand.id][0]
                gp = unpack_gelu_tanh(tail, nmap, uses, protected)
                if gp is not None and gp[0].id == c_user.id and all(u.id in set(gp[1]) for u in users[c_user.id]):
                    gelu = True
                    dead.extend(extra_c_dead)
                    dead.append(c_user.id)
                    dead.extend(d for d in gp[1] if d != tail.id)
                    cur = tail
                    break
    if f32_bias and not gelu:
        # Reject bias node with fused cast(f32) unless GeLU consumed it cleanly.
        cur = mm
        bias = None
        bias_needs_slice = False
        dead.clear()

    # Check optional residual add (only if no GELU, or even after GELU).
    if not gelu and uses[cur.id] == 1 and cur.id not in protected:
        user = users[cur.id][0]
        add_parts = unpack_add(user, nmap, uses, protected)
        if add_parts is not None:
            a, b, add_dead = add_parts
            other = b if a.id == cur.id else a
            if other.type == cur.type and pos[other.id] < pos[mm.id]:
                residual = other
                dead.append(cur.id)
                dead.extend(add_dead)
                cur = user

    # Check Split-K residual + RMSNorm -> NVFP4-5D for long-K down projections (K >= 8192 and K >= 4 * N).
    if (
        residual is not None and bias is None and not gelu
        and k >= 8192 and k >= 4 * n
    ):
        cur_users = users[cur.id]
        norm_users = [
            u for u in cur_users
            if u.op == "builtin.fused_region"
            and (u.attrs.get("schedule_hint") or {}).get("fusion_kind") == "rms_norm_cast"
        ]
        if len(norm_users) == 1 and norm_users[0].id not in protected:
            norm = norm_users[0]
            n_users = users[norm.id]
            if n_users and all(is_5d_nvfp4_matmul(u, nmap) is not None for u in n_users):
                emit_res = len(cur_users) > 1 or cur.id in protected
                hint = norm.attrs.get("schedule_hint") or {}
                norm_dead = tuple(dead) if emit_res else (*dead, cur.id)
                outs = (cur.id, norm.id) if emit_res else (norm.id,)
                return PrefixBlock(
                    kind="nvfp4_splitk_residual_norm",
                    anchor_id=norm.id,
                    output_ids=outs,
                    dead_ids=norm_dead,
                    payload={
                        "x": nmap[mm.inputs[0]], "mm": mm, "residual": residual,
                        "res_out": cur if emit_res else None, "norm_out": norm,
                        "norm_weight": nmap[norm.inputs[1]],
                        "epsilon": float(hint.get("epsilon", 1e-6)),
                        "weight_bias": float(hint.get("weight_bias", 0.0)),
                        "m": m, "n": n, "k": k, "emit_res": emit_res,
                    },
                )

    emit_nvfp4 = (
        gelu and uses[cur.id] == 1 and cur.id not in protected
        and is_5d_nvfp4_matmul(users[cur.id][0], nmap) is not None
    )
    return PrefixBlock(
        kind="nvfp4_linear_epilogue",
        anchor_id=cur.id,
        output_ids=(cur.id,),
        dead_ids=tuple(dead),
        payload={
            "x": nmap[mm.inputs[0]], "mm": mm, "out_node": cur,
            "bias": bias, "bias_needs_slice": bias_needs_slice,
            "residual": residual, "gelu": gelu, "emit_nvfp4": emit_nvfp4,
            "m": m, "n": n, "k": k,
        },
    )


__all__ = [
    "MAX_5D_ROWS",
    "MIN_5D_ROWS",
    "PrefixBlock",
    "is_5d_nvfp4_matmul",
    "match_geglu_5d",
    "match_linear_5d",
    "match_qkv_5d",
]
