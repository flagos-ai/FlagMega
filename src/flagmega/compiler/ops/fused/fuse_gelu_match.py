# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Structural matcher for expanded BF16->FP32->BF16 GeLU(tanh) high-level IR subgraphs."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from math import isclose, sqrt

from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, Node, logical_type
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.fusion.op_fusion import has_ops

_GELU_COEFF = 0.044715
_GELU_SQRT_2_PI = sqrt(2.0 / 3.141592653589793)


def post_op_chain(node: Node) -> tuple[Node, ...]:
    ops: list[Node] = []
    for fusion in node.attrs.get("post_ops") or ():
        if isinstance(fusion, Fusion):
            ops.extend(n for n in fusion.nodes if n.op != "builtin.var")
    return tuple(ops)


def pre_op_chain(node: Node, slot: str) -> tuple[Node, ...]:
    pre = (node.attrs.get("pre_ops") or {}).get(slot)
    if isinstance(pre, Fusion):
        return tuple(n for n in pre.nodes if n.op != "builtin.var")
    return ()


def _match_gelu_sigmoid_add(
    sig: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, list[str]] | None:
    sig_dead: list[str] = [sig.id]
    add_node: Node | None = None
    target_scale = 2.0 * _GELU_SQRT_2_PI
    if sig.op == "math.add" and not sig.attrs.get("pre_ops"):
        sp = post_op_chain(sig)
        if (
            len(sp) == 3
            and sp[0].op == "math.scale"
            and sp[1].op == "math.scale"
            and sp[2].op == "math.sigmoid"
            and isclose(float(sp[0].attrs["scale"]) * float(sp[1].attrs["scale"]), target_scale, rel_tol=1e-4)
        ):
            add_node = sig
    elif sig.op == "math.sigmoid" and not has_ops(sig.attrs):
        s2 = nmap[sig.inputs[0]]
        if s2.op == "math.scale" and uses[s2.id] == 1:
            sig_dead.append(s2.id)
            s1 = nmap[s2.inputs[0]]
            if (
                s1.op == "math.scale"
                and uses[s1.id] == 1
                and isclose(float(s1.attrs["scale"]) * float(s2.attrs["scale"]), target_scale, rel_tol=1e-4)
            ):
                sig_dead.append(s1.id)
                add_node = nmap[s1.inputs[0]]
    if add_node is None or add_node.op != "math.add" or len(add_node.inputs) != 2:
        return None
    if add_node.id not in sig_dead:
        if uses[add_node.id] != 1 or add_node.id in protected:
            return None
        sig_dead.append(add_node.id)
    return add_node, sig_dead


def _match_gelu_cube_branch(
    x_f32: Node, add_node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> list[str] | None:
    pairs = (
        (nmap[add_node.inputs[0]], nmap[add_node.inputs[1]]),
        (nmap[add_node.inputs[1]], nmap[add_node.inputs[0]]),
    )
    for xa, cb in pairs:
        if xa.id != x_f32.id or uses[cb.id] != 1 or cb.id in protected:
            continue
        cb_dead = [cb.id]
        cube_node: Node | None = None
        if cb.op == "math.mul" and not cb.attrs.get("pre_ops"):
            cp = post_op_chain(cb)
            if len(cp) == 1 and cp[0].op == "math.scale" and isclose(
                float(cp[0].attrs["scale"]), _GELU_COEFF, rel_tol=1e-4,
            ):
                cube_node = cb
        elif (
            cb.op == "math.scale"
            and not has_ops(cb.attrs)
            and isclose(float(cb.attrs["scale"]), _GELU_COEFF, rel_tol=1e-4)
        ):
            cand = nmap[cb.inputs[0]]
            if uses[cand.id] == 1 and cand.id not in protected:
                cb_dead.append(cand.id)
                cube_node = cand
        if cube_node is None or cube_node.op != "math.mul":
            continue
        c0, c1 = nmap[cube_node.inputs[0]], nmap[cube_node.inputs[1]]
        sq = c1 if c0.id == x_f32.id else (c0 if c1.id == x_f32.id else None)
        if (
            sq is None or sq.op != "math.mul" or has_ops(sq.attrs)
            or sq.inputs != (x_f32.id, x_f32.id) or uses[sq.id] != 1 or sq.id in protected
        ):
            continue
        cb_dead.append(sq.id)
        return cb_dead
    return None


def unpack_gelu_tanh(
    node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, tuple[str, ...]] | None:
    """Match the standard expanded BF16->FP32->BF16 GeLU(tanh) subgraph."""
    cur = node
    dead: list[str] = []
    if logical_type(cur.type).dtype != DType.BFLOAT16:
        return None
    if cur.op == "tensors.cast" and not has_ops(cur.attrs):
        dead.append(cur.id)
        cur = nmap[cur.inputs[0]]
        if uses[cur.id] != 1 or cur.id in protected:
            return None
        expect_cast_post = False
    else:
        expect_cast_post = True
    if cur.op != "math.mul" or cur.attrs.get("pre_ops"):
        return None
    post = post_op_chain(cur)
    if (expect_cast_post and (len(post) != 1 or post[0].op != "tensors.cast")) or (not expect_cast_post and post):
        return None
    dead.append(cur.id)
    a, b = nmap[cur.inputs[0]], nmap[cur.inputs[1]]
    for x_f32, sig in ((a, b), (b, a)):
        if logical_type(x_f32.type).dtype != DType.FLOAT32 or uses[sig.id] != 1 or sig.id in protected:
            continue
        sig_match = _match_gelu_sigmoid_add(sig, nmap, uses, protected)
        if sig_match is None:
            continue
        add_node, sig_dead = sig_match
        cb_dead = _match_gelu_cube_branch(x_f32, add_node, nmap, uses, protected)
        if cb_dead is not None:
            return x_f32, tuple(dead + sig_dead + cb_dead)
    return None


def append_gelu_tanh_body(
    base_id: str, x_bf16: Node, existing: set[str], body: list[Node], fresh_id_fn,
) -> Node:
    """Append exact BF16->FP32->BF16 GeLU(tanh) nodes to a fused region body."""
    x_f32 = make_node(fresh_id_fn(f"{base_id}_gf", existing), "tensors.cast", (x_bf16,), attrs={"dtype": "float32"})
    sq = make_node(fresh_id_fn(f"{base_id}_gsq", existing), "math.mul", (x_f32, x_f32))
    cube = make_node(fresh_id_fn(f"{base_id}_gc", existing), "math.mul", (x_f32, sq))
    sc_c = make_node(fresh_id_fn(f"{base_id}_gsc", existing), "math.scale", (cube,), attrs={"scale": _GELU_COEFF})
    add = make_node(fresh_id_fn(f"{base_id}_ga", existing), "math.add", (x_f32, sc_c))
    sc1 = make_node(fresh_id_fn(f"{base_id}_gs1", existing), "math.scale", (add,), attrs={"scale": _GELU_SQRT_2_PI})
    sc2 = make_node(fresh_id_fn(f"{base_id}_gs2", existing), "math.scale", (sc1,), attrs={"scale": 2.0})
    sig = make_node(fresh_id_fn(f"{base_id}_gsig", existing), "math.sigmoid", (sc2,))
    mul = make_node(fresh_id_fn(f"{base_id}_gm", existing), "math.mul", (x_f32, sig))
    out = make_node(fresh_id_fn(f"{base_id}_go", existing), "tensors.cast", (mul,), attrs={"dtype": "bfloat16"})
    body.extend((x_f32, sq, cube, sc_c, add, sc1, sc2, sig, mul, out))
    return out


__all__ = ["append_gelu_tanh_body", "post_op_chain", "pre_op_chain", "unpack_gelu_tanh"]
