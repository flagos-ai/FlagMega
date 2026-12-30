# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level IR fusion of dual RMSNorm, GQA decode, and GDN producers into Q8_1 regions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_gated_blocks import _quant_encoding_name
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import (
    DType,
    Node,
    QuantizedTensorType,
    RefType,
    TensorType,
    VectorType,
    logical_type,
)
from flagmega.ir.fusion.op_fusion import has_ops


def decouple_unused_gdn_projection_input(nodes: list[Node]) -> list[Node]:
    """Rewire unused GDN projection_input when preprojected_gates=True so input_norm can fuse."""
    nmap = {n.id: n for n in nodes}
    out: list[Node] = []
    for node in nodes:
        if (
            node.op == "nn.gated_delta_net"
            and len(node.inputs) >= 4
            and node.attrs.get("preprojected_gates") is True
            and node.attrs.get("variant") != "kda"
        ):
            proj = nmap.get(node.inputs[3])
            is_norm = proj is not None and (
                proj.op == "nn.rms_norm"
                or (proj.op == "builtin.fused_region"
                    and (proj.attrs.get("schedule_hint") or {}).get("fusion_kind") == "rms_norm_cast")
            )
            if is_norm and nmap[proj.inputs[0]].type == proj.type:
                out.append(replace(node, inputs=(*node.inputs[:3], proj.inputs[0], *node.inputs[4:])))
                continue
        out.append(node)
    return out


def unpack_plain_bf16_add(
    node: Node | None, expected_type, protected: set[str], nmap: Mapping[str, Node], uses: Counter[str],
) -> tuple[Node, Node, Node, tuple[str, ...]] | None:
    """Match plain or vectorized BF16 residual add; return (a0, a1, add_body, extra_retired)."""
    if node is None or node.id in protected or node.type != expected_type:
        return None
    if node.op == "math.add" and not has_ops(node.attrs) and len(node.inputs) == 2:
        a0, a1 = nmap[node.inputs[0]], nmap[node.inputs[1]]
        if a0.type == expected_type and a1.type == expected_type:
            return a0, a1, replace(node, metadata={}), ()
        return None
    if node.op == "tensors.repack" and not has_ops(node.attrs) and len(node.inputs) == 1:
        comp = nmap.get(node.inputs[0])
        if (
            comp is None or comp.op != "math.vectorized_binary" or comp.attrs.get("binary_op") != "add"
            or has_ops(comp.attrs) or uses[comp.id] != 1 or comp.id in protected or len(comp.inputs) != 2
        ):
            return None
        p0, p1 = nmap.get(comp.inputs[0]), nmap.get(comp.inputs[1])
        if (
            p0 is None or p1 is None or p0.op != "tensors.repack" or p1.op != "tensors.repack"
            or uses[p0.id] != 1 or uses[p1.id] != 1 or p0.id in protected or p1.id in protected
        ):
            return None
        a0, a1 = nmap[p0.inputs[0]], nmap[p1.inputs[0]]
        if a0.type == expected_type and a1.type == expected_type:
            add_body = Node(node.id, "math.add", (a0.id, a1.id), node.type)
            return a0, a1, add_body, (comp.id, p0.id, p1.id)
    return None


def try_fuse_dual_rms_norm_q8(
    lhs_id: str,
    lhs: Node,
    qid: str,
    nmap: Mapping[str, Node],
    uses: Counter[str],
    protected: set[str],
    retired: set[str],
    supported_kinds: Collection[str],
    extract_rms_norm_parts,
) -> tuple[Node, tuple[Node, ...], tuple[str, ...]] | None:
    """Fuse concat(rms_norm(x0, w0), rms_norm(x1, w1)) + quantize_q8_1."""
    if (
        "dual_rms_norm_q8_1" not in supported_kinds
        or lhs.op != "tensors.concat" or has_ops(lhs.attrs) or len(lhs.inputs) != 2
    ):
        return None
    out_t = logical_type(lhs.type)
    if (
        not isinstance(out_t, TensorType) or out_t.rank != 2 or out_t.dtype != DType.BFLOAT16
        or int(lhs.attrs.get("axis", -1)) not in (1, -1)
    ):
        return None
    n0, n1 = nmap.get(lhs.inputs[0]), nmap.get(lhs.inputs[1])
    if (
        n0 is None or n1 is None or n0.id == n1.id
        or n0.id in protected or n1.id in protected
        or n0.id in retired or n1.id in retired
        or uses[n0.id] != 1 or uses[n1.id] != 1
    ):
        return None
    p0, p1 = extract_rms_norm_parts(n0, nmap), extract_rms_norm_parts(n1, nmap)
    if p0 is None or p1 is None:
        return None
    src0, w0, ops0, _, hint0 = p0
    src1, w1, ops1, _, hint1 = p1
    t0, t1 = logical_type(src0.type), logical_type(src1.type)
    if (
        not isinstance(t0, TensorType) or not isinstance(t1, TensorType)
        or t0.rank != 2 or t1.rank != 2
        or t0.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or t1.dtype not in (DType.BFLOAT16, DType.FLOAT32)
        or not t0.shape[1].is_fixed or not t1.shape[1].is_fixed
        or t0.shape[1].fixed_value != t1.shape[1].fixed_value
        or len({src0.id, w0.id, src1.id, w1.id}) != 4
    ):
        return None
    k_half = t0.shape[1].fixed_value
    warps = 8 if k_half % 1024 == 0 else (4 if k_half % 512 == 0 else 0)
    if warps == 0:
        return None
    cat_body = replace(lhs, metadata={})
    q_body = make_node(f"{qid}_q", "tensors.quantize", (cat_body,), attrs={"encoding": "q8_1"})
    fused = _build_region_node(
        qid,
        (src0, w0, src1, w1),
        (*ops0, *ops1, cat_body, q_body),
        (q_body.id,),
        pattern="norm_quant",
        schedule_hint={
            "fusion_kind": "dual_rms_norm_q8_1",
            "encoding": "q8_1",
            "epsilon_0": hint0["epsilon"],
            "weight_bias_0": hint0["weight_bias"],
            "fp32_scale_mul_0": hint0["fp32_scale_mul"],
            "epsilon_1": hint1["epsilon"],
            "weight_bias_1": hint1["weight_bias"],
            "fp32_scale_mul_1": hint1["fp32_scale_mul"],
            "compute_num_warps": warps,
        },
        metadata=lhs.metadata,
    )
    return fused, (fused,), (lhs_id, n0.id, n1.id)


def fuse_gqa_q8_regions(nodes: list[Node], protected: set[str]) -> tuple[list[Node], bool]:
    """Upgrade gqa_decode_fused + quantize_q8_1 into single-launch gqa_decode_fused_q8."""
    nmap = {n.id: n for n in nodes}
    pos = {n.id: idx for idx, n in enumerate(nodes)}
    uses = Counter(inp for n in nodes for inp in n.inputs)
    replace_node: dict[str, tuple[Node, ...]] = {}
    retired: set[str] = set()

    for q_node in nodes:
        if q_node.op != "builtin.fused_region" or q_node.id in retired:
            continue
        q_hint = q_node.attrs.get("schedule_hint") or {}
        if q_hint.get("fusion_kind") != "quantize_q8_1" or len(q_node.inputs) != 1:
            continue
        src = nmap.get(q_node.inputs[0])
        if src is None or src.id in protected or src.id in retired or uses[src.id] != 1:
            continue
        reshape_node = src if (src.op == "tensors.reshape" and not has_ops(src.attrs)) else None
        get_out = nmap.get(reshape_node.inputs[0]) if reshape_node is not None else src
        if (
            get_out is None or get_out.op != "builtin.get_item" or get_out.attrs.get("index") != 0
            or get_out.id in protected or get_out.id in retired or uses[get_out.id] != 1
        ):
            continue
        gqa = nmap.get(get_out.inputs[0])
        if (
            gqa is None or gqa.op != "builtin.fused_region" or gqa.id in retired or gqa.id in replace_node
            or (gqa.attrs.get("schedule_hint") or {}).get("fusion_kind") != "gqa_decode_fused"
            or any(not n.effect.is_pure for n in nodes[pos[gqa.id] + 1 : pos[q_node.id]])
        ):
            continue
        region = gqa.attrs["region"]
        old_out_id, state_out_id = region.region.outputs
        new_body = [n for n in region.nodes if n.op != "builtin.var"]
        tail_id = old_out_id
        if reshape_node is not None:
            new_body.append(replace(reshape_node, inputs=(tail_id,), metadata={}))
            tail_id = reshape_node.id
        tail_node = next(n for n in new_body if n.id == tail_id)
        q_body = make_node(f"{q_node.id}_q", "tensors.quantize", (tail_node,), attrs={"encoding": "q8_1"})
        new_body.append(q_body)
        new_hint = {
            **dict(gqa.attrs["schedule_hint"]),
            "fusion_kind": "gqa_decode_fused_q8",
            "exact_div": bool(q_hint.get("exact_div", False)),
        }
        upgraded = _build_region_node(
            gqa.id, tuple(nmap[inp] for inp in gqa.inputs), tuple(new_body), (q_body.id, state_out_id),
            pattern="attention_epilogue", schedule_hint=new_hint, metadata=gqa.metadata,
        )
        new_get_q = Node(
            q_node.id, "builtin.get_item", (upgraded.id,), q_node.type,
            attrs={"index": 0}, metadata=q_node.metadata,
        )
        replace_node[gqa.id] = (upgraded, new_get_q)
        retired.update({get_out.id, q_node.id})
        if reshape_node is not None:
            retired.add(reshape_node.id)

    if not replace_node:
        return nodes, False
    out: list[Node] = []
    for n in nodes:
        if n.id in replace_node:
            out.extend(replace_node[n.id])
        elif n.id not in retired:
            out.append(n)
    return out, True


def _match_gdn_conv_and_rec(
    q_node: Node,
    nmap: Mapping[str, Node],
    users_by_id: Mapping[str, list[Node]],
    uses: Counter[str],
    protected: set[str],
    retired: set[str],
    replace_node: Mapping[str, tuple[Node, ...]],
):
    rec_0 = nmap.get(q_node.inputs[0])
    if (
        rec_0 is None or rec_0.op != "builtin.get_item" or rec_0.attrs.get("index") != 0
        or rec_0.id in protected or rec_0.id in retired or uses[rec_0.id] != 1
    ):
        return None
    rec = nmap.get(rec_0.inputs[0])
    if (
        rec is None or rec.op != "nn.gated_delta_net" or has_ops(rec.attrs)
        or rec.id in retired or rec.id in replace_node
        or rec.attrs.get("variant") == "kda" or not rec.attrs.get("preprojected_gates")
        or rec.attrs.get("deferred_updates", False) or rec.attrs.get("round_normalized_qk", False)
    ):
        return None
    key_dim = int(rec.attrs.get("key_head_dim", 0))
    val_dim = int(rec.attrs.get("value_head_dim", 0))
    n_kh = int(rec.attrs.get("num_key_heads", 0))
    n_vh = int(rec.attrs.get("num_value_heads", 0))
    if key_dim != 128 or val_dim != 128 or n_kh <= 0 or n_vh <= 0 or n_vh % n_kh != 0:
        return None
    other_users = [u for u in users_by_id.get(rec.id, ()) if u.id != rec_0.id]
    ext_state_item = None
    if other_users:
        if len(other_users) != 1 or other_users[0].op != "builtin.get_item" or other_users[0].attrs.get("index") != 1:
            return None
        ext_state_item = other_users[0]
    conv_0 = nmap[rec.inputs[1]]
    if (
        conv_0.op != "builtin.get_item" or conv_0.attrs.get("index") != 0
        or conv_0.id in protected or conv_0.id in retired or uses[conv_0.id] != 1
    ):
        return None
    conv = nmap.get(conv_0.inputs[0])
    if (
        conv is None or conv.op != "nn.gdn_convolution" or has_ops(conv.attrs)
        or conv.id in protected or conv.id in retired or int(conv.attrs.get("conv_kernel_size", 0)) != 4
    ):
        return None
    qkv, state_in = nmap[conv.inputs[0]], nmap[conv.inputs[1]]
    qkv_t, state_t = logical_type(qkv.type), logical_type(state_in.type)
    if (
        not isinstance(qkv_t, TensorType) or qkv_t.rank != 2 or qkv_t.dtype != DType.BFLOAT16
        or not all(d.is_fixed for d in qkv_t.shape) or not isinstance(state_t, RefType)
    ):
        return None
    rows, conv_channels = qkv_t.shape[0].fixed_value, qkv_t.shape[1].fixed_value
    if not (1 <= rows <= 16) or conv_channels != (2 * n_kh * key_dim + n_vh * val_dim):
        return None
    sfields = dict(state_t.fields)
    conv_f, rec_f = sfields.get("convolution"), sfields.get("recurrent")
    if (
        not isinstance(conv_f, TensorType) or not isinstance(rec_f, TensorType)
        or not isinstance(rec_f.dtype, VectorType) or rec_f.dtype.elem_type != DType.FLOAT32
        or not conv_f.shape[-1].is_fixed or conv_f.shape[-1].fixed_value != 3
    ):
        return None
    return rec, rec_0, ext_state_item, conv, conv_0, rows, conv_channels, n_kh, n_vh, key_dim, val_dim


def _match_iq4_ab_pair(
    b_node: Node, a_node: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str], retired: set[str],
):
    if (
        b_node.op != "math.matmul" or a_node.op != "math.matmul"
        or has_ops(b_node.attrs) or has_ops(a_node.attrs)
        or not b_node.attrs.get("transpose_b") or not a_node.attrs.get("transpose_b")
        or b_node.attrs.get("transpose_a") or a_node.attrs.get("transpose_a")
        or b_node.id in protected or a_node.id in protected
        or b_node.id in retired or a_node.id in retired
        or uses[b_node.id] != 1 or uses[a_node.id] != 1
        or b_node.inputs[0] != a_node.inputs[0]
    ):
        return None
    act_q8, wb_q, wa_q = nmap[b_node.inputs[0]], nmap[b_node.inputs[1]], nmap[a_node.inputs[1]]
    if (
        isinstance(act_q8.type, QuantizedTensorType) and act_q8.type.encoding.name == "q8_1"
        and act_q8.type.shape[1].is_fixed and act_q8.type.shape[1].fixed_value % 512 == 0
        and wb_q.op == "tensors.quantize" and wa_q.op == "tensors.quantize"
        and _quant_encoding_name(wb_q) == "iq4_xs" and _quant_encoding_name(wa_q) == "iq4_xs"
    ):
        return act_q8, wb_q, wa_q
    return None


def _resolve_gdn_state_chain(
    conv: Node, rec: Node, state_in: Node, nmap: Mapping[str, Node], uses: Counter[str], protected: set[str],
):
    conv_body: list[Node] = [replace(conv, metadata={}), replace(nmap[rec.inputs[1]], metadata={})]
    extra_dead: set[str] = set()
    state_out_node = nmap[conv.inputs[3]] if len(conv.inputs) == 4 else None
    if state_out_node is not None:
        if (
            len(rec.inputs) != 10 or rec.inputs[0] != state_in.id
            or rec.inputs[9] != state_out_node.id or uses[conv.id] != 1
        ):
            return None
        return conv_body, state_out_node, extra_dead
    rec_state_in = nmap[rec.inputs[0]]
    if (
        len(rec.inputs) != 9 or rec_state_in.op != "builtin.get_item"
        or rec_state_in.attrs.get("index") != 1 or rec_state_in.inputs != (conv.id,)
        or rec_state_in.id in protected or uses[rec_state_in.id] != 1 or uses[conv.id] != 2
    ):
        return None
    extra_dead.add(rec_state_in.id)
    conv_body.append(replace(rec_state_in, metadata={}))
    return conv_body, None, extra_dead


def fuse_gdn_q8_regions(
    nodes: list[Node], protected: set[str], existing_ids: set[str], fresh_id,
) -> tuple[list[Node], bool]:
    """Fuse gdn_convolution + optional Q8_1 a/b projections + gated_delta_net + quantize_q8_1."""
    nmap = {n.id: n for n in nodes}
    pos = {n.id: idx for idx, n in enumerate(nodes)}
    users_by_id: dict[str, list[Node]] = {}
    for n in nodes:
        for inp in n.inputs:
            users_by_id.setdefault(inp, []).append(n)
    uses = Counter(inp for n in nodes for inp in n.inputs)
    replace_node: dict[str, tuple[Node, ...]] = {}
    retired: set[str] = set()

    for q_node in nodes:
        if q_node.op != "builtin.fused_region" or q_node.id in retired:
            continue
        q_hint = q_node.attrs.get("schedule_hint") or {}
        if q_hint.get("fusion_kind") != "quantize_q8_1" or len(q_node.inputs) != 1:
            continue
        matched = _match_gdn_conv_and_rec(q_node, nmap, users_by_id, uses, protected, retired, replace_node)
        if matched is None:
            continue
        rec, rec_0, ext_state_item, conv, conv_0, rows, conv_channels, n_kh, n_vh, key_dim, val_dim = matched
        qkv, state_in, conv_w = nmap[conv.inputs[0]], nmap[conv.inputs[1]], nmap[conv.inputs[2]]
        chain = _resolve_gdn_state_chain(conv, rec, state_in, nmap, uses, protected)
        if chain is None:
            continue
        conv_body, state_out_node, extra_dead = chain
        dead_ids = {conv.id, conv_0.id, rec.id, rec_0.id, q_node.id, *extra_dead}
        if any(not n.effect.is_pure and n.id not in dead_ids for n in nodes[pos[conv.id] + 1 : pos[q_node.id]]):
            continue

        z_node, proj_in = nmap[rec.inputs[2]], nmap[rec.inputs[3]]
        b_node, a_node = nmap[rec.inputs[4]], nmap[rec.inputs[5]]
        a_log, dt_bias, norm_w = nmap[rec.inputs[6]], nmap[rec.inputs[7]], nmap[rec.inputs[8]]
        ab_pair = _match_iq4_ab_pair(b_node, a_node, nmap, uses, protected, retired)
        if ab_pair is not None:
            act_q8, wb_q, wa_q = ab_pair
            ab_body = [replace(b_node, metadata={}), replace(a_node, metadata={})]
            dead_ids.update((b_node.id, a_node.id))
            outer = [state_in, qkv, conv_w, z_node, act_q8, wb_q, wa_q, a_log, dt_bias, norm_w, proj_in]
        else:
            ab_body = []
            outer = [state_in, qkv, conv_w, z_node, b_node, a_node, a_log, dt_bias, norm_w, proj_in]
        if state_out_node is not None:
            outer.append(state_out_node)
        if len({n.id for n in outer}) != len(outer) or any(pos[n.id] > pos[rec.id] for n in outer):
            continue

        rec_0_body = replace(rec_0, metadata={})
        q_body = make_node(f"{q_node.id}_q", "tensors.quantize", (rec_0_body,), attrs={"encoding": "q8_1"})
        if ext_state_item is not None:
            rec_1_body = replace(ext_state_item, metadata={})
            dead_ids.add(ext_state_item.id)
        else:
            rec_1_body = Node(
                fresh_id(f"{rec.id}_state_out", existing_ids),
                "builtin.get_item",
                (rec.id,),
                (state_out_node or state_in).type,
                attrs={"index": 1},
            )
        fused = _build_region_node(
            fresh_id(f"{rec.id}_fused_q8", existing_ids),
            tuple(outer),
            (*conv_body, *ab_body, replace(rec, metadata={}), rec_0_body, rec_1_body, q_body),
            (q_body.id, rec_1_body.id),
            pattern="norm_quant",
            schedule_hint={
                "fusion_kind": "gdn_fused_q8",
                "encoding": "q8_1",
                "fused_ab_q8": ab_pair is not None,
                "out_of_place_state": state_out_node is not None,
                "rows": rows,
                "conv_channels": conv_channels,
                "num_key_heads": n_kh,
                "num_value_heads": n_vh,
                "key_head_dim": key_dim,
                "value_head_dim": val_dim,
                "round_products": bool(conv.attrs.get("round_products", True)),
                "round_before_activation": bool(conv.attrs.get("round_before_activation", True)),
                "accumulation_order": str(conv.attrs.get("accumulation_order", "current_first")),
                "qk_norm_mode": str(rec.attrs.get("qk_norm_mode", "clamp")),
                "qk_norm_epsilon": float(rec.attrs.get("qk_norm_epsilon", 1e-12)),
                "round_beta": bool(rec.attrs.get("round_beta", True)),
                "epsilon": float(rec.attrs.get("epsilon", 1e-6)),
                "value_head_order": str(rec.attrs.get("value_head_order", "tiled")),
                "round_core": bool(rec.attrs.get("round_core", False)),
                "output_gate": str(rec.attrs.get("output_gate", "silu")),
                "exact_div": bool(q_hint.get("exact_div", False)),
            },
            metadata=rec.metadata,
        )
        get_q = Node(
            q_node.id, "builtin.get_item", (fused.id,), q_node.type,
            attrs={"index": 0}, metadata=q_node.metadata,
        )
        emitted = [fused, get_q]
        if ext_state_item is not None:
            emitted.append(Node(
                ext_state_item.id, "builtin.get_item", (fused.id,), ext_state_item.type,
                attrs={"index": 1}, metadata=ext_state_item.metadata,
            ))
        replace_node[rec.id] = tuple(emitted)
        retired.update(dead_ids - {rec.id})

    if not replace_node:
        return nodes, False
    out: list[Node] = []
    for n in nodes:
        if n.id in replace_node:
            out.extend(replace_node[n.id])
        elif n.id not in retired:
            out.append(n)
    return out, True


__all__ = ["fuse_gdn_q8_regions", "fuse_gqa_q8_regions", "try_fuse_dual_rms_norm_q8"]
