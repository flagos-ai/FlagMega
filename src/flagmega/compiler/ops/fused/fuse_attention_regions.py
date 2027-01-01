# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level IR matchers for fused decode attention regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.rewrite.engine.fusion_registry import register_fusion_matcher
from flagmega.compiler.ops.fused.fuse_structured_regions import (
    _build_region_node,
    _is_single_owner_float,
)
from flagmega.ir.core.model import DType, Node, RefType, TensorType, VectorType, logical_type
from flagmega.ir.fusion.model import Fusion
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.ir.schemas.states.paged_attention import (
    is_ragged_paged_type,
    paged_attention_state_config_from_type,
)


def _unpack_norm_chain(
    node: Node | None,
    node_map: Mapping[str, Node],
    uses: Counter[str],
    protected: set[str],
) -> tuple[Node, Node, tuple[Node, ...], float, float] | None:
    if node is None or node.id in protected or uses[node.id] != 1 or has_ops(node.attrs):
        return None
    if node.op == "nn.rms_norm":
        return (
            node_map[node.inputs[0]], node_map[node.inputs[1]], (node,),
            float(node.attrs.get("epsilon", 0.0)), float(node.attrs.get("weight_bias", 0.0)),
        )
    if node.op == "tensors.cast":
        norm = node_map.get(node.inputs[0])
        if (
            norm is None or norm.op != "nn.rms_norm" or has_ops(norm.attrs)
            or norm.id in protected or uses[norm.id] != 1
        ):
            return None
        c_in, w = node_map.get(norm.inputs[0]), node_map.get(norm.inputs[1])
        if (
            c_in is None or w is None or c_in.op != "tensors.cast" or has_ops(c_in.attrs)
            or c_in.id in protected or uses[c_in.id] != 1
        ):
            return None
        x = node_map.get(c_in.inputs[0])
        if x is None or logical_type(x.type) != logical_type(node.type):
            return None
        return (
            x, w, (c_in, norm, node),
            float(norm.attrs.get("epsilon", 0.0)), float(norm.attrs.get("weight_bias", 0.0)),
        )
    return None


def _unpack_interleaved_q_gate(
    q_3d: Node,
    gate_3d: Node,
    node_map: Mapping[str, Node],
    uses: Counter[str],
    protected: set[str],
    num_q_heads: int,
    head_dim: int,
) -> tuple[Node, tuple[Node, ...]] | None:
    if (
        q_3d.op != "tensors.reshape" or gate_3d.op != "tensors.reshape"
        or q_3d.id in protected or gate_3d.id in protected
        or uses[q_3d.id] != 1 or uses[gate_3d.id] != 1
        or has_ops(q_3d.attrs) or has_ops(gate_3d.attrs)
    ):
        return None
    sq, sg = node_map.get(q_3d.inputs[0]), node_map.get(gate_3d.inputs[0])
    if (
        sq is None or sg is None or sq.op != "tensors.slice" or sg.op != "tensors.slice"
        or sq.id in protected or sg.id in protected or uses[sq.id] != 1 or uses[sg.id] != 1
        or has_ops(sq.attrs) or has_ops(sg.attrs) or sq.inputs != sg.inputs
    ):
        return None
    r4 = node_map.get(sq.inputs[0])
    if r4 is None or r4.op != "tensors.reshape" or has_ops(r4.attrs) or r4.id in protected or uses[r4.id] != 2:
        return None
    r4_t = logical_type(r4.type)
    if (
        not isinstance(r4_t, TensorType) or r4_t.rank != 4 or not all(d.is_fixed for d in r4_t.shape[1:])
        or (r4_t.shape[1].fixed_value, r4_t.shape[2].fixed_value, r4_t.shape[3].fixed_value)
        != (num_q_heads, 2, head_dim)
    ):
        return None
    try:
        q_ranges = dict(Slice.ranges(r4_t, Slice.normalize_attrs(sq.attrs)))
        g_ranges = dict(Slice.ranges(r4_t, Slice.normalize_attrs(sg.attrs)))
    except Exception:
        return None
    if q_ranges.get(2) != range(0, 1, 1) or g_ranges.get(2) != range(1, 2, 1):
        return None
    if any(ax in q_ranges or ax in g_ranges for ax in (0, 1, 3)):
        return None
    q_proj = node_map.get(r4.inputs[0])
    if q_proj is None or not _is_single_owner_float(q_proj.type):
        return None
    qp_t = logical_type(q_proj.type)
    if not isinstance(qp_t, TensorType) or qp_t.rank != 2 or qp_t.shape[1].fixed_value != 2 * num_q_heads * head_dim:
        return None
    return q_proj, (r4, sq, q_3d, sg, gate_3d)


def _unpack_head_reshape(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, tuple[Node, ...]]:
    if node.op == "tensors.reshape" and not has_ops(node.attrs) and node.id not in protected and uses[node.id] == 1:
        src = node_map.get(node.inputs[0])
        if src is not None and _is_single_owner_float(src.type):
            src_t = logical_type(src.type)
            if isinstance(src_t, TensorType) and src_t.rank == 2:
                return src, (node,)
    return node, ()


def _is_single_sigmoid(body) -> bool:
    if isinstance(body, Fusion):
        return (
            len(body.nodes) == 2 and body.nodes[0].op == "builtin.var"
            and body.nodes[1].op == "math.sigmoid" and body.nodes[1].inputs == (body.nodes[0].id,)
            and body.output == body.nodes[1].id
        )
    if isinstance(body, Mapping):
        nodes = body.get("nodes", ())
        return len(nodes) == 2 and nodes[1].get("op") == "math.sigmoid"
    return False


def _unpack_sigmoid_mul(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
) -> tuple[Node, Node, Node | None] | None:
    """Return (attn_unpacked, gate_3d, optional_sigmoid_node) for attn * sigmoid(gate)."""
    if node.op != "math.mul" or node.attrs.get("post_ops"):
        return None
    pre_ops = node.attrs.get("pre_ops") or {}
    if pre_ops:
        if len(pre_ops) != 1:
            return None
        if "rhs" in pre_ops and _is_single_sigmoid(pre_ops["rhs"]):
            a, g = node_map.get(node.inputs[0]), node_map.get(node.inputs[1])
            return (a, g, None) if a is not None and g is not None else None
        if "lhs" in pre_ops and _is_single_sigmoid(pre_ops["lhs"]):
            a, g = node_map.get(node.inputs[1]), node_map.get(node.inputs[0])
            return (a, g, None) if a is not None and g is not None else None
        return None
    for a_idx, s_idx in ((0, 1), (1, 0)):
        cand_a, cand_s = node_map.get(node.inputs[a_idx]), node_map.get(node.inputs[s_idx])
        if (
            cand_a is not None and cand_s is not None and cand_s.op == "math.sigmoid"
            and not has_ops(cand_s.attrs) and cand_s.id not in protected and uses[cand_s.id] == 1
        ):
            return cand_a, node_map[cand_s.inputs[0]], cand_s
    return None


def _match_paged_attn_core(
    node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str],
    num_q_heads: int, head_dim: int,
):
    unpacked = _unpack_sigmoid_mul(node, node_map, uses, protected)
    if unpacked is None:
        return None
    attn_unpacked, gate_3d, sigmoid_n = unpacked
    unpack_ops = [attn_unpacked] if (attn_unpacked.op == "tensors.repack" and not has_ops(attn_unpacked.attrs)) else []
    if unpack_ops and (attn_unpacked.id in protected or uses[attn_unpacked.id] != 1):
        return None
    attn = node_map.get(attn_unpacked.inputs[0]) if unpack_ops else attn_unpacked
    if (
        attn is None or attn.op != "nn.paged_attention" or has_ops(attn.attrs)
        or attn.id in protected or uses[attn.id] != 1 or len(attn.inputs) != 3
        or tuple(attn.attrs.get("layout", ())) != ("seq", "head", "dim")
    ):
        return None
    q_packed, v_upd, layer_id = (node_map.get(i) for i in attn.inputs)
    if (
        q_packed is None or v_upd is None or layer_id is None
        or v_upd.op != "nn.update_paged_attention_kv_cache" or has_ops(v_upd.attrs)
        or v_upd.attrs.get("cache_kind") != "value" or tuple(v_upd.attrs.get("layout", ())) != ("seq", "head", "dim")
        or v_upd.inputs[2] != layer_id.id or uses[v_upd.id] != 1
    ):
        return None
    v_packed, k_upd, _, advance_v = (node_map.get(i) for i in v_upd.inputs)
    if (
        v_packed is None or k_upd is None or advance_v is None
        or k_upd.op != "nn.update_paged_attention_kv_cache" or has_ops(k_upd.attrs)
        or k_upd.id in protected or uses[k_upd.id] != 1 or k_upd.attrs.get("cache_kind") != "key"
        or tuple(k_upd.attrs.get("layout", ())) != ("seq", "head", "dim") or k_upd.inputs[2] != layer_id.id
    ):
        return None
    k_packed, state_in, _, advance_k = (node_map.get(i) for i in k_upd.inputs)
    if (
        k_packed is None or state_in is None or advance_k is None
        or not isinstance(logical_type(state_in.type), RefType)
        or advance_k.op != "builtin.scalar_const" or advance_k.attrs.get("value") is not False
    ):
        return None
    cfg = paged_attention_state_config_from_type(state_in.type)
    kv_field = dict(logical_type(state_in.type).fields).get("kv_caches")
    if (
        not isinstance(kv_field, TensorType) or not isinstance(kv_field.dtype, VectorType)
        or kv_field.dtype.elem_type != DType.BFLOAT16 or cfg.num_kv_heads <= 0
        or num_q_heads % cfg.num_kv_heads != 0 or cfg.block_size % 16 != 0 or cfg.head_dim != head_dim
    ):
        return None
    return (
        attn, attn_unpacked, unpack_ops, gate_3d, sigmoid_n, q_packed, k_packed, v_packed,
        k_upd, v_upd, state_in, layer_id, advance_k, advance_v, cfg,
    )


def _match_rope_and_norms(
    q_packed: Node, k_packed: Node, v_packed: Node,
    node_map: Mapping[str, Node], uses: Counter[str], protected: set[str], head_dim: int,
):
    pack_ops: list[Node] = []
    unpacked: list[Node] = []
    for pnode in (q_packed, k_packed, v_packed):
        if pnode.op == "tensors.repack" and not has_ops(pnode.attrs):
            if pnode.id in protected or uses[pnode.id] != 1:
                return None
            pack_ops.append(pnode)
            unpacked.append(node_map[pnode.inputs[0]])
        else:
            unpacked.append(pnode)
    q_rope, k_rope, v_3d = unpacked
    if (
        q_rope.op != "nn.rope" or k_rope.op != "nn.rope"
        or has_ops(q_rope.attrs) or has_ops(k_rope.attrs)
        or q_rope.id in protected or k_rope.id in protected
        or uses[q_rope.id] != 1 or uses[k_rope.id] != 1
        or q_rope.inputs[1] != k_rope.inputs[1]
        or bool(q_rope.attrs.get("interleaved", False)) or bool(k_rope.attrs.get("interleaved", False))
        or bool(q_rope.attrs.get("round_products", False)) != bool(k_rope.attrs.get("round_products", False))
    ):
        return None
    rope_table = node_map.get(q_rope.inputs[1])
    if rope_table is None:
        return None
    rt_t = logical_type(rope_table.type)
    if not isinstance(rt_t, TensorType) or rt_t.rank != 3 or not rt_t.shape[2].is_fixed:
        return None
    rotary_dim = rt_t.shape[2].fixed_value * 2
    if rotary_dim <= 0 or rotary_dim > head_dim or (rotary_dim & (rotary_dim - 1)) != 0:
        return None
    q_norm = _unpack_norm_chain(node_map.get(q_rope.inputs[0]), node_map, uses, protected)
    k_norm = _unpack_norm_chain(node_map.get(k_rope.inputs[0]), node_map, uses, protected)
    if q_norm is None or k_norm is None:
        return None
    return pack_ops, q_rope, k_rope, v_3d, rope_table, rotary_dim, q_norm, k_norm


@register_fusion_matcher(
    name="FuseGqaDecode",
    pattern="attention_epilogue",
    root_op="math.mul",
    multi_output=True,
    egraph=False,
    order=25,
)
def _match_gqa_decode(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    """Match QK-RMSNorm + packed-table RoPE + paged KV update + paged attn + sigmoid gate."""
    if node.op != "math.mul" or node.attrs.get("post_ops") or not _is_single_owner_float(node.type):
        return None
    out_t = logical_type(node.type)
    if (
        not isinstance(out_t, TensorType) or out_t.rank != 3 or out_t.dtype != DType.BFLOAT16
        or not all(d.is_fixed for d in out_t.shape)
    ):
        return None
    rows, num_q_heads, head_dim = (d.fixed_value for d in out_t.shape)
    if not (1 <= rows <= 16) or head_dim % 32 != 0 or head_dim > 256:
        return None
    core = _match_paged_attn_core(node, node_map, uses, protected, num_q_heads, head_dim)
    if core is None:
        return None
    (
        attn, attn_unpacked, unpack_ops, gate_3d, sigmoid_n, q_p, k_p, v_p,
        k_upd, v_upd, state_in, layer_id, adv_k, adv_v, cfg,
    ) = core
    rn = _match_rope_and_norms(q_p, k_p, v_p, node_map, uses, protected, head_dim)
    if rn is None:
        return None
    pack_ops, q_rope, k_rope, v_3d, rope_table, rotary_dim, q_norm, k_norm = rn
    q_3d, q_weight, q_norm_ops, q_eps, q_wb = q_norm
    k_3d, k_weight, k_norm_ops, k_eps, k_wb = k_norm

    interleaved_qg = _unpack_interleaved_q_gate(q_3d, gate_3d, node_map, uses, protected, num_q_heads, head_dim)
    k_src, k_reshape_ops = _unpack_head_reshape(k_3d, node_map, uses, protected)
    v_src, v_reshape_ops = _unpack_head_reshape(v_3d, node_map, uses, protected)
    extra_ops: list[Node] = [*(interleaved_qg[1] if interleaved_qg else ()), *k_reshape_ops, *v_reshape_ops]
    if interleaved_qg is not None:
        outer_inputs: list[Node] = [interleaved_qg[0], k_src, v_src, q_weight, k_weight, rope_table, state_in, layer_id]
    else:
        outer_inputs = [q_3d, gate_3d, k_src, v_src, q_weight, k_weight, rope_table, state_in, layer_id]
    if adv_v.op != "builtin.scalar_const":
        outer_inputs.append(adv_v)
    fused_id = f"{node.id}_gqa_fused"
    if len({n.id for n in outer_inputs}) != len(outer_inputs) or fused_id in node_map:
        return None

    sig_body = (
        replace(sigmoid_n, metadata={})
        if sigmoid_n is not None
        else Node(f"{node.id}_sig", "math.sigmoid", (gate_3d.id,), gate_3d.type)
    )
    mul_body = (
        replace(node, metadata={})
        if sigmoid_n is not None
        else Node(node.id, "math.mul", (attn_unpacked.id, sig_body.id), node.type)
    )
    raw_body = [
        *(replace(n, metadata={}) for n in (*extra_ops, *q_norm_ops, *k_norm_ops)),
        replace(q_rope, metadata={}), replace(k_rope, metadata={}),
        *(replace(n, metadata={}) for n in pack_ops),
        replace(adv_k, metadata={}), replace(k_upd, metadata={}),
        *([] if adv_v.op != "builtin.scalar_const" or adv_v.id == adv_k.id else [replace(adv_v, metadata={})]),
        replace(v_upd, metadata={}), replace(attn, metadata={}),
        *(replace(n, metadata={}) for n in unpack_ops),
        sig_body, mul_body,
    ]
    unique_body = tuple({bn.id: bn for bn in raw_body}.values())
    fused = _build_region_node(
        fused_id,
        tuple(outer_inputs),
        unique_body,
        (node.id, v_upd.id),
        pattern="attention_epilogue",
        schedule_hint={
            "fusion_kind": "gqa_decode_fused",
            "interleaved_q_gate": interleaved_qg is not None,
            "is_ragged": is_ragged_paged_type(state_in.type),
            "rows": rows,
            "num_q_heads": num_q_heads,
            "num_kv_heads": cfg.num_kv_heads,
            "head_dim": head_dim,
            "rotary_dim": rotary_dim,
            "block_size": cfg.block_size,
            "scale": float(attn.attrs.get("scale", head_dim ** -0.5)),
            "q_epsilon": q_eps,
            "k_epsilon": k_eps,
            "q_weight_bias": q_wb,
            "k_weight_bias": k_wb,
            "round_products": bool(q_rope.attrs.get("round_products", False)),
            "advance_const": adv_v.attrs.get("value") if adv_v.op == "builtin.scalar_const" else None,
        },
        metadata=attn.metadata,
    )
    get_out = Node(node.id, "builtin.get_item", (fused.id,), node.type, attrs={"index": 0}, metadata=node.metadata)
    get_state = Node(
        v_upd.id, "builtin.get_item", (fused.id,), v_upd.type, attrs={"index": 1}, metadata=v_upd.metadata,
    )
    dead = tuple(
        n.id for n in unique_body
        if n.id != node.id and n.op != "builtin.scalar_const" and (sigmoid_n is not None or n.id != sig_body.id)
    )
    chain = tuple(
        n for n in unique_body
        if n.op != "builtin.scalar_const" and (sigmoid_n is not None or n.id != sig_body.id)
    )
    return (fused, get_out, get_state), dead, chain, "attention_epilogue", "gqa_decode_fused"


@register_fusion_matcher(
    name="FusePagedAttentionGate", pattern="attention_epilogue", root_op="math.mul", order=26,
)
def _match_paged_attention_gate(node: Node, node_map: Mapping[str, Node], uses: Counter[str], protected: set[str]):
    unpacked = _unpack_sigmoid_mul(node, node_map, uses, protected)
    if unpacked is None or not _is_single_owner_float(node.type):
        return None
    value, gate, sigmoid = unpacked
    if value.type != gate.type or value.type != node.type:
        return None
    repack = value.op == "tensors.repack" and not has_ops(value.attrs)
    attn = node_map[value.inputs[0]] if repack else value
    if (
        attn.op != "nn.paged_attention" or len(attn.inputs) != 3 or has_ops(attn.attrs)
        or attn.attrs.get("compute_profile") or attn.attrs.get("probability_rounding", "normalized") != "normalized"
        or tuple(attn.attrs["layout"]) != ("seq", "head", "dim")
        or any(op.id in protected or uses[op.id] != 1 for op in (attn, value))
    ):
        return None
    q, state, layer = (node_map[key] for key in attn.inputs)
    cfg = paged_attention_state_config_from_type(state.type)
    if cfg.kv_quant != "fp8_e4m3" or cfg.head_dim != 256 or cfg.block_size % 64:
        return None
    out = logical_type(node.type)
    if out.rank != 3:
        return None
    tokens, heads, dim = out.shape
    if (
        out.dtype != DType.BFLOAT16 or not dim.is_fixed or dim.fixed_value != cfg.head_dim
        or not heads.is_fixed or heads.fixed_value != 8 * cfg.num_kv_heads
        or ((tokens.minimum or 0) < 17 and (tokens.maximum is None or tokens.maximum > 16))
        or (cfg.num_seqs is not None and cfg.num_seqs.maximum != 1)
    ):
        return None
    # Moving a state read past a write to the same resource would change the cache observed by attention.
    between = False
    for item in node_map.values():
        if item.id == node.id:
            break
        if (between and item.effect.resource == attn.effect.resource
                and item.effect.kind.value in ("write", "read_write")):
            return None
        if item.id == attn.id:
            between = True
    sig = sigmoid if sigmoid is not None else Node(f"{node.id}_sig", "math.sigmoid", (gate.id,), gate.type)
    mul = node if sigmoid is not None else Node(node.id, "math.mul", (value.id, sig.id), node.type)
    chain = (attn, *((value,) if repack else ()), sig, mul)
    if len({q.id, state.id, layer.id, gate.id}) != 4 or (sigmoid is None and sig.id in node_map):
        return None
    fused = _build_region_node(
        node.id, (q, state, layer, gate), tuple(replace(op, metadata={}) for op in chain), (node.id,),
        pattern="attention_epilogue",
        schedule_hint={"fusion_kind": "paged_attention_gate", **attn.attrs},
        metadata=node.metadata,
    )
    dead = tuple(op.id for op in chain[:-1] if op.id in node_map)
    return fused, dead, chain, "attention_epilogue", "paged_attention_gate"


__all__ = []
