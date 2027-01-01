# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse decomposed split-half full/partial RoPE subgraphs into nn.rope."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.ir import DimConst, DType, IRModule, Node, TensorType, logical_type
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.types.vector_storage import VectorType


def _unwrap_cast_f32(node: Node, node_map: Mapping[str, Node]) -> Node:
    if node.op == "tensors.cast" and logical_type(node.type).dtype == DType.FLOAT32:
        return node_map[node.inputs[0]]
    return node


def _last_axis_slice_bounds(node: Node, node_map: Mapping[str, Node]) -> tuple[str, int, int] | None:
    if node.op != "tensors.slice":
        return None
    src = logical_type(node_map[node.inputs[0]].type)
    if not isinstance(src, TensorType) or src.rank != 3 or isinstance(src.dtype, VectorType):
        return None
    if not (src.shape[1].is_fixed and src.shape[2].is_fixed):
        return None
    try:
        ranges = Slice.ranges(src, Slice.normalize_attrs(node.attrs))
    except Exception:
        return None
    last = None
    for axis, rng in ranges:
        if axis == 2:
            if rng.step != 1:
                return None
            last = (rng.start, rng.stop)
        else:
            dim = src.shape[axis]
            if dim.is_fixed and rng != range(0, dim.fixed_value, 1):
                return None
    return None if last is None else (node.inputs[0], last[0], last[1])


def _unwrap_table_arg(node: Node, node_map: Mapping[str, Node], extent: int) -> str | None:
    cur = node
    if cur.op == "tensors.broadcast_to":
        cur = node_map[cur.inputs[0]]
        if cur.op == "tensors.reshape":
            cur = node_map[cur.inputs[0]]
        if cur.op == "tensors.cast" and logical_type(cur.type).dtype == DType.FLOAT32:
            cur = node_map[cur.inputs[0]]
    t = logical_type(cur.type)
    if (
        isinstance(t, TensorType)
        and t.rank in (2, 3)
        and t.shape[-1].is_fixed
        and t.shape[-1].fixed_value == extent
    ):
        return cur.id
    return None


def _match_split_half_rope(
    node: Node,
    node_map: Mapping[str, Node],
    uses: Counter[str],
    *,
    fuse_repeated_fp32: bool,
) -> tuple[str, str, str, int] | None:
    """Match apply_rotary(value, cosine, sine, rotary_dim=extent) on rank-3 tensors."""
    out_t = logical_type(node.type)
    if not isinstance(out_t, TensorType) or out_t.rank != 3 or isinstance(out_t.dtype, VectorType):
        return None
    if not (out_t.shape[1].is_fixed and out_t.shape[2].is_fixed):
        return None
    head_dim = out_t.shape[2].fixed_value

    cast_node = node
    tail_src = None
    extent = head_dim
    if node.op == "tensors.concat" and len(node.inputs) == 2 and node.attrs.get("axis", -1) in (-1, 2):
        cast_node = node_map[node.inputs[0]]
        tail = _last_axis_slice_bounds(node_map[node.inputs[1]], node_map)
        if tail is None or tail[2] != head_dim or tail[1] <= 0 or tail[1] % 2 != 0:
            return None
        tail_src, extent = tail[0], tail[1]
    if cast_node.op == "tensors.cast" and logical_type(cast_node.type).dtype == out_t.dtype:
        add_node = node_map[cast_node.inputs[0]]
    elif (fuse_repeated_fp32 and out_t.dtype == DType.FLOAT32
          and node.metadata.get("rotary_repeated_tables") is True):
        add_node = cast_node
    else:
        return None
    if add_node.op != "math.add" or len(add_node.inputs) != 2:
        return None
    m0, m1 = node_map[add_node.inputs[0]], node_map[add_node.inputs[1]]
    if m0.op != "math.mul" or m1.op != "math.mul":
        return None
    prefix, cos_b = node_map[m0.inputs[0]], node_map[m0.inputs[1]]
    rotated, sin_b = node_map[m1.inputs[0]], node_map[m1.inputs[1]]
    if prefix.op != "tensors.concat" or rotated.op != "tensors.concat":
        return None
    if len(prefix.inputs) != 2 or len(rotated.inputs) != 2:
        return None
    left_id, right_id = prefix.inputs
    neg_right = node_map[rotated.inputs[0]]
    if (
        neg_right.op != "math.scale"
        or float(neg_right.attrs.get("scale", 0.0)) != -1.0
        or neg_right.inputs != (right_id,)
        or rotated.inputs[1] != left_id
    ):
        return None
    left_sl = _last_axis_slice_bounds(_unwrap_cast_f32(node_map[left_id], node_map), node_map)
    right_sl = _last_axis_slice_bounds(_unwrap_cast_f32(node_map[right_id], node_map), node_map)
    half = extent // 2
    if left_sl is None or right_sl is None:
        return None
    if left_sl[0] != right_sl[0] or left_sl[1:] != (0, half) or right_sl[1:] != (half, extent):
        return None
    val_id = left_sl[0]
    if tail_src is not None and tail_src != val_id:
        return None
    if logical_type(node_map[val_id].type) != out_t:
        return None
    cos_id = _unwrap_table_arg(cos_b, node_map, extent)
    sin_id = _unwrap_table_arg(sin_b, node_map, extent)
    if cos_id is None or sin_id is None:
        return None
    del uses
    return val_id, cos_id, sin_id, extent


def _build_rope_table_nodes(
    cos_id: str,
    sin_id: str,
    extent: int,
    node_map: Mapping[str, Node],
    existing_ids: set[str],
) -> tuple[str, list[Node]]:
    half = extent // 2
    tokens_dim = logical_type(node_map[cos_id].type).shape[0]
    half_t = TensorType(DType.FLOAT32, (tokens_dim, DimConst(half)))
    cat_t = TensorType(DType.FLOAT32, (tokens_dim, DimConst(extent)))
    tbl_t = TensorType(DType.FLOAT32, (tokens_dim, DimConst(2), DimConst(half)))
    created: list[Node] = []

    def fresh(stem: str) -> str:
        name, idx = stem, 1
        while name in existing_ids:
            name, idx = f"{stem}_{idx}", idx + 1
        existing_ids.add(name)
        return name

    def half_f32(src_id: str, tag: str) -> str:
        src_t = logical_type(node_map[src_id].type)
        cur_id = src_id
        if src_t.dtype != DType.FLOAT32:
            cid = fresh(f"{src_id}_{tag}_f32")
            full_t = TensorType(DType.FLOAT32, src_t.shape)
            created.append(Node(cid, "tensors.cast", (src_id,), full_t, attrs={"dtype": DType.FLOAT32}))
            cur_id = cid
        sid = fresh(f"{src_id}_{tag}_half")
        if src_t.rank == 3:
            sl_t = TensorType(DType.FLOAT32, (tokens_dim, DimConst(1), DimConst(half)))
            sl_attrs = {"starts": (0, 0), "ends": (1, half), "axes": (1, 2), "steps": (1, 1)}
            created.append(Node(sid, "tensors.slice", (cur_id,), sl_t, attrs=sl_attrs))
            rid = fresh(f"{src_id}_{tag}_flat")
            r_shape = (tokens_dim.fixed_value if tokens_dim.is_fixed else -1, half)
            created.append(Node(rid, "tensors.reshape", (sid,), half_t, attrs={"shape": r_shape}))
            return rid
        sl_attrs = {"starts": (0,), "ends": (half,), "axes": (-1,), "steps": (1,)}
        created.append(Node(sid, "tensors.slice", (cur_id,), half_t, attrs=sl_attrs))
        return sid

    c_half = half_f32(cos_id, "cos")
    s_half = half_f32(sin_id, "sin")
    cat_id = fresh(f"{cos_id}_rope_cat")
    created.append(Node(cat_id, "tensors.concat", (c_half, s_half), cat_t, attrs={"axis": -1}))
    tbl_id = fresh(f"{cos_id}_rope_table")
    tbl_shape = (tokens_dim.fixed_value if tokens_dim.is_fixed else -1, 2, half)
    created.append(Node(tbl_id, "tensors.reshape", (cat_id,), tbl_t, attrs={"shape": tbl_shape}))
    return tbl_id, created


def fuse_rotary_blocks(module: IRModule, *, fuse_repeated_fp32: bool = False) -> IRModule:
    """Replace decomposed split-half full/partial RoPE subgraphs with nn.rope."""
    node_map = module.node_map
    uses = Counter(inp for n in module.nodes for inp in n.inputs)
    existing_ids = set(node_map)
    table_cache: dict[tuple[str, str, int], str] = {}
    replacements: dict[str, list[Node]] = {}
    fn_outputs = {out for fn in module.functions for out in fn.outputs}

    for node in module.nodes:
        matched = _match_split_half_rope(node, node_map, uses, fuse_repeated_fp32=fuse_repeated_fp32)
        if matched is None:
            continue
        val_id, cos_id, sin_id, extent = matched
        key = (cos_id, sin_id, extent)
        emitted: list[Node] = []
        if key not in table_cache:
            tbl_id, tbl_nodes = _build_rope_table_nodes(cos_id, sin_id, extent, node_map, existing_ids)
            table_cache[key] = tbl_id
            emitted.extend(tbl_nodes)
        rope_node = Node(
            id=node.id,
            op="nn.rope",
            inputs=(val_id, table_cache[key]),
            type=node.type,
            attrs={"interleaved": False, "round_products": False},
            metadata=dict(node.metadata),
        )
        emitted.append(rope_node)
        replacements[node.id] = emitted

    if not replacements:
        return module

    rebuilt: list[Node] = []
    for node in module.nodes:
        if node.id in replacements:
            rebuilt.extend(replacements[node.id])
        else:
            rebuilt.append(node)

    # Dead-code eliminate the retired intermediate ops of the replaced RoPE chains.
    live: set[str] = set(fn_outputs)
    for node in rebuilt:
        if node.op in ("builtin.var", "builtin.weight", "builtin.const_asset", "builtin.call"):
            live.add(node.id)
    for node in reversed(rebuilt):
        if node.id in live:
            live.update(node.inputs)
    pruned = tuple(n for n in rebuilt if n.id in live)
    return replace(module, nodes=pruned)
