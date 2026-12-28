# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level IR matchers for SwiGLU, paired GLU, and gated residual fused regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.rules.neutral.fusion.fuse_structured_regions import (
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
    fused = _build_region_node(
        node.id, (src,),
        (replace(gate_s, metadata={}), replace(up_s, metadata={}), silu_node, mul_node),
        (mul_node.id,),
        pattern="elementwise_chain",
        schedule_hint={"fusion_kind": "swiglu", "gate_first": g_info[0] == 0},
        metadata=node.metadata,
    )
    return fused, (gate_s.id, up_s.id, *extra), (gate_s, up_s, node), "elementwise_chain", "swiglu"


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
                (gate_t.rank == 2 and gate_t.shape[0].fixed_value == 1 and gate_t.shape[1] == out_t.shape[1])
                or (gate_t.rank == 1 and gate_t.shape[0] == out_t.shape[1])
            ):
                if len({res.id, branch.id, gate.id}) != 3:
                    continue
                return res, branch, gate, mul, tuple(bcast_nodes), tuple(retired)
    return None


def _match_gated_residual_add(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    parts = _match_gated_add_parts(node, node_map, uses, protected)
    if parts is None:
        return None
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


def _match_gated_residual_norm(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    if node.op != "nn.layer_norm" or has_ops(node.attrs) or not _is_single_owner_float(node.type):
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
