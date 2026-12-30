# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable high-level IR matchers and constant-expression packers for NVFP4 fusions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_gated_blocks import _quant_encoding_name
from flagmega.compiler.ops.fused.fuse_gelu_match import post_op_chain, pre_op_chain, unpack_gelu_tanh
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DistributedType, DType, IRModule, Node, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.core.verify import verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.types.data_type import VectorType
from flagmega.ir.types.distributed_inference import all_broadcast


def fresh_id(base: str, existing: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in existing:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    existing.add(candidate)
    return candidate


def peel_sharded_view(node: Node, nmap: Mapping[str, Node]) -> Node:
    while node.op == "distributed.sharded_view" and len(node.inputs) == 1:
        node = nmap[node.inputs[0]]
    return node


def is_broadcast_type(ir_type) -> bool:
    return not isinstance(ir_type, DistributedType) or all_broadcast(ir_type)


def fixed_shape(ir_type) -> tuple[int, ...] | None:
    t = logical_type(ir_type)
    if not isinstance(t, TensorType) or not all(d.is_fixed for d in t.shape):
        return None
    return tuple(d.fixed_value for d in t.shape)


def recipe_map(module: IRModule) -> dict[str, tuple[Node, ...]]:
    return {r.id: r.nodes for r in module.constant_recipes}


def _recipe_output_node(node: Node, recipes: Mapping[str, tuple[Node, ...]]) -> tuple[Node, Mapping[str, Node]] | None:
    if node.op != "builtin.const_asset":
        return None
    r_id = node.attrs.get("recipe")
    if not isinstance(r_id, str) or r_id not in recipes:
        return None
    r_nodes = recipes[r_id]
    r_map = {rn.id: rn for rn in r_nodes}
    out_id = node.attrs.get("output")
    target = r_map.get(out_id) if isinstance(out_id, str) else (r_nodes[-1] if r_nodes else None)
    return (target, r_map) if target is not None else None


def unpack_add(
    node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, Node, tuple[str, ...]] | None:
    """Match plain ``math.add(a, b)`` or vectorized ``repack(vectorized_binary('add', repack(a), repack(b)))``."""
    if node.op == "math.add" and not has_ops(node.attrs) and len(node.inputs) == 2:
        return nmap[node.inputs[0]], nmap[node.inputs[1]], ()
    if node.op == "tensors.repack" and not has_ops(node.attrs) and "transform" not in node.attrs:
        comp = nmap.get(node.inputs[0])
        if (
            comp is None or comp.op != "math.vectorized_binary" or has_ops(comp.attrs)
            or comp.attrs.get("binary_op") != "add" or uses[comp.id] != 1 or comp.id in protected
        ):
            return None
        p0, p1 = nmap.get(comp.inputs[0]), nmap.get(comp.inputs[1])
        if p0 is None or p1 is None:
            return None
        dead = [comp.id]
        unpacked: list[Node] = []
        for p in (p0, p1):
            if p.op == "tensors.repack" and "transform" not in p.attrs:
                if uses[p.id] == 1 and p.id not in protected:
                    dead.append(p.id)
                unpacked.append(nmap[p.inputs[0]])
            elif p.op == "builtin.const_asset":
                unpacked.append(p)
            else:
                return None
        return unpacked[0], unpacked[1], tuple(dead)
    return None


def extract_1d_bias(
    node: Node, width: int, nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
) -> tuple[Node, bool] | None:
    """Return ``(bias_node, needs_row0_slice)`` for a broadcast 1D ``(width,)`` bias (open or frozen)."""
    cur = peel_sharded_view(node, nmap)
    if cur.op == "tensors.broadcast_to" and not has_ops(cur.attrs) and len(cur.inputs) == 1:
        src = nmap[cur.inputs[0]]
        if fixed_shape(src.type) == (width,):
            return src, False
    if cur.op == "tensors.repack" and "transform" not in cur.attrs and len(cur.inputs) == 1:
        return extract_1d_bias(nmap[cur.inputs[0]], width, nmap, recipes)
    rec = _recipe_output_node(cur, recipes)
    if rec is not None:
        r_out, r_map = rec
        inner = peel_sharded_view(r_out, r_map)
        if inner.op == "tensors.repack" and "transform" not in inner.attrs and len(inner.inputs) == 1:
            inner = peel_sharded_view(r_map[inner.inputs[0]], r_map)
        if inner.op == "tensors.broadcast_to" and len(inner.inputs) == 1:
            src = r_map[inner.inputs[0]]
            if fixed_shape(src.type) == (width,):
                return cur, True
    return None


def materialize_1d_bias(
    bias_node: Node, needs_slice: bool, width: int, existing: set[str], emitted: list[Node],
) -> Node:
    if not needs_slice:
        return bias_node
    cur = bias_node
    # Unpack vectorized lanes first if the frozen bias was repacked.
    lt = logical_type(cur.type)
    if isinstance(lt, TensorType) and isinstance(lt.dtype, VectorType):
        cur = make_node(
            fresh_id(f"{bias_node.id}_unpk", existing), "tensors.repack", (cur,),
            attrs={"axes": (1,)},
        )
        emitted.append(cur)
    sl = make_node(
        fresh_id(f"{bias_node.id}_r0", existing), "tensors.slice", (cur,),
        attrs={"axes": (0,), "starts": (0,), "ends": (1,)},
    )
    rs = make_node(
        fresh_id(f"{bias_node.id}_1d", existing), "tensors.reshape", (sl,),
        attrs={"shape": (width,)},
    )
    emitted.extend((sl, rs))
    return rs


def extract_splat_scalar(
    node: Node, nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
) -> float | None:
    cur = peel_sharded_view(node, nmap)
    if cur.op == "builtin.splat_const" and "value" in cur.attrs:
        return float(cur.attrs["value"])
    rec = _recipe_output_node(cur, recipes)
    if rec is not None:
        r_out, r_map = rec
        inner = peel_sharded_view(r_out, r_map)
        if inner.op == "builtin.splat_const" and "value" in inner.attrs:
            return float(inner.attrs["value"])
    return None


def _is_constant_expr(node: Node, nmap: Mapping[str, Node]) -> bool:
    stack, seen = [node], set()
    while stack:
        cur = stack.pop()
        if cur.id in seen or cur.op in ("builtin.const_asset", "builtin.weight", "builtin.splat_const"):
            continue
        if not cur.inputs or not cur.effect.is_pure:
            return False
        seen.add(cur.id)
        stack.extend(nmap[inp] for inp in cur.inputs)
    return True


def is_nvfp4_weight(node: Node, nmap: Mapping[str, Node]) -> bool:
    return (
        node.op == "tensors.quantize"
        and _quant_encoding_name(node) == "nvfp4"
        and node.attrs.get("scale_block") == (1, 16)
        and node.attrs.get("dequant_dtype") in (None, "bfloat16")
        and len(node.inputs) == 3
        and isinstance(node.type, QuantizedTensorType)
        and is_broadcast_type(node.type)
        and all(_is_constant_expr(nmap[inp], nmap) for inp in node.inputs)
    )


def unpack_nvfp4_weight_parts(
    q_node: Node, nmap: Mapping[str, Node], existing: set[str], emitted: list[Node],
) -> tuple[Node, Node, Node, int, int]:
    """Return ``(codes_u8, row_major_scales, global_scale_f32, N, K)`` for a block-16 NVFP4 weight."""
    codes = nmap[q_node.inputs[0]]
    scales = nmap[q_node.inputs[1]]
    gscale = nmap[q_node.inputs[2]]
    n = q_node.type.shape[-2].fixed_value
    k = q_node.type.shape[-1].fixed_value
    if q_node.attrs.get("swizzled_scales"):
        raw = peel_sharded_view(scales, nmap)
        if raw.op == "tensors.repack" and raw.attrs.get("transform") == "swizzle_block_scale":
            scales = nmap[raw.inputs[0]]
        else:
            block_rows = int(q_node.attrs.get("scale_block_rows", 128))
            unswz = make_node(
                fresh_id(f"{scales.id}_unswz", existing), "tensors.repack", (scales,),
                attrs={
                    "transform": "unswizzle_block_scale",
                    "options": {"rows": n, "groups": k // 16, "block_rows": block_rows},
                },
            )
            emitted.append(unswz)
            scales = unswz
    return codes, scales, gscale, n, k


def unpack_adarms(
    node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, Node, Node, float, float, tuple[str, ...]] | None:
    """Match ``cast_bf16(rms_norm(cast_f32(x), cast_f32(scale), eps, weight_bias)) + broadcast(shift)``."""
    if node.id in protected or node.op != "math.add" or node.attrs.get("post_ops") or len(node.inputs) != 2:
        return None
    out_t = logical_type(node.type)
    if not isinstance(out_t, TensorType) or out_t.rank != 2 or out_t.dtype != DType.BFLOAT16:
        return None
    shape = fixed_shape(node.type)
    if shape is None:
        return None
    _, width = shape
    pre_ops = node.attrs.get("pre_ops") or {}
    if len(pre_ops) > 1:
        return None
    for norm_idx, shift_idx in ((0, 1), (1, 0)):
        slot = "lhs" if norm_idx == 0 else "rhs"
        other_slot = "rhs" if norm_idx == 0 else "lhs"
        if other_slot in pre_ops:
            continue
        norm_in = nmap[node.inputs[norm_idx]]
        bcast = nmap[node.inputs[shift_idx]]
        if bcast.op != "tensors.broadcast_to" or has_ops(bcast.attrs):
            continue
        shift = nmap[bcast.inputs[0]]
        if fixed_shape(shift.type) != (width,) or logical_type(shift.type).dtype != DType.BFLOAT16:
            continue
        dead: list[str] = [node.id]
        if uses[bcast.id] == 1 and bcast.id not in protected:
            dead.append(bcast.id)
        if slot in pre_ops:
            chain = pre_op_chain(node, slot)
            if len(chain) != 1 or chain[0].op != "tensors.cast":
                continue
            rms = norm_in
        elif (
            norm_in.op == "tensors.cast" and not has_ops(norm_in.attrs)
            and uses[norm_in.id] == 1 and norm_in.id not in protected
        ):
            dead.append(norm_in.id)
            rms = nmap[norm_in.inputs[0]]
        else:
            continue
        if rms.op != "nn.rms_norm" or has_ops(rms.attrs) or uses[rms.id] != 1 or rms.id in protected:
            continue
        cx, cw = nmap[rms.inputs[0]], nmap[rms.inputs[1]]
        if (
            cx.op != "tensors.cast" or cw.op != "tensors.cast"
            or has_ops(cx.attrs) or has_ops(cw.attrs)
            or uses[cx.id] != 1 or uses[cw.id] != 1
            or cx.id in protected or cw.id in protected
        ):
            continue
        x, scale = nmap[cx.inputs[0]], nmap[cw.inputs[0]]
        if (
            logical_type(x.type).dtype != DType.BFLOAT16
            or logical_type(scale.type).dtype != DType.BFLOAT16
            or fixed_shape(scale.type) != (width,)
        ):
            continue
        dead.extend((rms.id, cx.id, cw.id))
        eps = float(rms.attrs.get("epsilon", 1e-6))
        wb = float(rms.attrs.get("weight_bias", 0.0))
        return x, scale, shift, eps, wb, tuple(dead)
    return None


def interleave_head_halves(node: Node, head_dim: int, existing: set[str], emitted: list[Node]) -> Node:
    """Reorder ``(H * head_dim, K)`` into ``(H, head_dim // 2, 2, K) -> (H * head_dim, K)``."""
    shape = fixed_shape(node.type)
    assert shape is not None and len(shape) == 2
    n, k = shape
    heads, half = n // head_dim, head_dim // 2
    r1 = make_node(
        fresh_id(f"{node.id}_h1", existing), "tensors.reshape", (node,), attrs={"shape": (heads, 2, half, k)},
    )
    p1 = make_node(fresh_id(f"{node.id}_hp", existing), "tensors.permute", (r1,), attrs={"axes": (0, 2, 1, 3)})
    r2 = make_node(fresh_id(f"{node.id}_h2", existing), "tensors.reshape", (p1,), attrs={"shape": (n, k)})
    emitted.extend((r1, p1, r2))
    return r2


def interleave_pair_stride(
    first: Node, second: Node, stride: int, existing: set[str], emitted: list[Node],
) -> Node:
    """Interleave two ``(N, K)`` matrices in blocks of ``stride`` rows into ``(2 * N, K)``."""
    shape = fixed_shape(first.type)
    assert shape is not None and len(shape) == 2
    n, k = shape
    b = n // stride
    r1 = make_node(
        fresh_id(f"{first.id}_a", existing), "tensors.reshape", (first,), attrs={"shape": (b, 1, stride, k)},
    )
    r2 = make_node(
        fresh_id(f"{second.id}_b", existing), "tensors.reshape", (second,), attrs={"shape": (b, 1, stride, k)},
    )
    cat = make_node(fresh_id(f"{first.id}_c", existing), "tensors.concat", (r1, r2), attrs={"axis": 1})
    out = make_node(fresh_id(f"{first.id}_o", existing), "tensors.reshape", (cat,), attrs={"shape": (2 * n, k)})
    emitted.extend((r1, r2, cat, out))
    return out


def swizzle_nvfp4_scales(
    scales: Node, rows: int, groups: int, block_rows: int, existing: set[str], emitted: list[Node],
) -> Node:
    opts = {"rows": rows, "groups": groups, "block_rows": block_rows}
    swz = make_node(
        fresh_id(f"{scales.id}_s{block_rows}", existing), "tensors.repack", (scales,),
        attrs={"transform": "swizzle_block_scale", "options": opts},
    )
    emitted.append(swz)
    return swz


def concat_global_scales(gscales: tuple[Node, ...], existing: set[str], emitted: list[Node]) -> Node:
    flat: list[Node] = []
    for g in gscales:
        r = make_node(fresh_id(f"{g.id}_flat", existing), "tensors.reshape", (g,), attrs={"shape": (1,)})
        emitted.append(r)
        flat.append(r)
    cat = make_node(fresh_id(f"{gscales[0].id}_gcat", existing), "tensors.concat", tuple(flat), attrs={"axis": 0})
    emitted.append(cat)
    return cat


def prune_and_verify(module: IRModule, out_nodes: list[Node]) -> IRModule:
    """Drop dead pure nodes and unreachable constant recipes, then verify."""
    out_map = {n.id: n for n in out_nodes}
    live: set[str] = set()
    stack = [nid for fn in module.functions for nid in (*fn.parameters, *fn.outputs)]
    while stack:
        nid = stack.pop()
        if nid not in live and nid in out_map:
            live.add(nid)
            stack.extend(out_map[nid].inputs)
    live_recipes = {n.attrs.get("recipe") for n in out_nodes if n.id in live and n.op == "builtin.const_asset"}
    kept = [
        n for n in out_nodes
        if n.id in live
        or (n.op == "builtin.const_asset" and n.attrs.get("recipe") in live_recipes)
        or not n.effect.is_pure
    ]
    kept_ids = {n.id for n in kept}
    kept_recipes = tuple(r for r in module.constant_recipes if r.id in live_recipes)
    points = tuple(p for p in module.selection_points if p.owner in kept_ids)
    valid_pids = {p.id for p in points}
    selections = tuple(s for s in module.selections if s.point_id in valid_pids)
    return verify_module(
        replace(
            module,
            nodes=tuple(kept),
            constant_recipes=kept_recipes,
            selection_points=points,
            selections=selections,
        )
    )


__all__ = [
    "concat_global_scales", "extract_1d_bias", "extract_splat_scalar", "fixed_shape", "fresh_id",
    "interleave_head_halves", "interleave_pair_stride", "is_broadcast_type", "is_nvfp4_weight",
    "materialize_1d_bias", "peel_sharded_view", "post_op_chain", "pre_op_chain", "prune_and_verify",
    "recipe_map", "swizzle_nvfp4_scales", "unpack_add", "unpack_adarms", "unpack_gelu_tanh",
    "unpack_nvfp4_weight_parts",
]
