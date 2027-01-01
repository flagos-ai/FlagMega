# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""High-level IR hoisting and fusion of dynamic activation quantization (NVFP4 / Q8_1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Mapping
from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_gated_blocks import _quant_encoding_name
from flagmega.compiler.ops.fused.fuse_projection_regions import (
    extract_rms_norm_parts,
    fuse_q6_split_norms,
    fuse_router_norms,
)
from flagmega.compiler.ops.fused.fuse_q8_producers import (
    decouple_unused_gdn_projection_input,
    fuse_gdn_q8_regions,
    fuse_gqa_q8_regions,
    try_fuse_dual_rms_norm_q8,
    unpack_plain_bf16_add,
)
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node, _is_single_owner_float
from flagmega.compiler.ops.fused.fuse_swiglu_scale import fuse_rms_norm_concat, fuse_rms_norm_nvfp4
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, IRModule, Node, QuantizedTensorType, TensorType, logical_type
from flagmega.ir.core.verify import verify_module
from flagmega.ir.fusion.op_fusion import has_ops
from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify


def _fresh_id(base: str, existing: set[str]) -> str:
    candidate, suffix = base, 1
    while candidate in existing:
        candidate, suffix = f"{base}_{suffix}", suffix + 1
    existing.add(candidate)
    return candidate


def _collect_nvfp4_groups(
    nodes: list[Node], nmap: Mapping[str, Node], hardware, allowed: tuple[str, ...], w4a4_set: frozenset[str],
    *, batch_invariant: bool,
) -> dict[tuple[str, bool], list[tuple[str, object]]]:
    q_groups: dict[tuple[str, bool], list[tuple[str, object]]] = {}
    for node in nodes:
        if (
            node.op != "math.matmul" or has_ops(node.attrs)
            or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
            or node.attrs.get("activation_quantization", "none") != "none"
        ):
            continue
        lhs, rhs = nmap[node.inputs[0]], nmap[node.inputs[1]]
        if isinstance(lhs.type, QuantizedTensorType) or not _is_single_owner_float(lhs.type):
            continue
        if (
            rhs.op != "tensors.quantize" or _quant_encoding_name(rhs) != "nvfp4"
            or rhs.attrs.get("scale_block") != (1, 16)
            or rhs.attrs.get("dequant_dtype") not in (None, "bfloat16")
        ):
            continue
        lhs_t, out_t = logical_type(lhs.type), logical_type(node.type)
        if (
            not isinstance(lhs_t, TensorType) or lhs_t.rank != 2 or lhs_t.dtype != DType.BFLOAT16
            or not lhs_t.shape[1].is_fixed or not out_t.shape[1].is_fixed
        ):
            continue
        tokens_dim, width_dim = out_t.shape
        k, width = lhs_t.shape[1].fixed_value, width_dim.fixed_value
        if k % 128 != 0:
            continue
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        rule = lookup_schedule_rule(
            hardware,
            ScheduleProblem(
                "matmul", m=m_max, n=width, k=k, dtype=DType.BFLOAT16,
                weight_encoding="nvfp4", activation_encoding="nvfp4",
            ),
            allowed_variants=allowed,
        )
        if rule is None or rule.variant not in w4a4_set or k % rule.candidate.tile_k != 0:
            continue
        # Verification must agree with single-token decode for every accepted prefix.
        per_tensor = not batch_invariant and bool(rule.extra_param("quant_per_tensor_scale", False))
        q_groups.setdefault((lhs.id, per_tensor), []).append((node.id, rule))
    return q_groups


def _hoist_nvfp4(
    nodes: list[Node],
    hardware,
    protected: set[str],
    existing_ids: set[str],
    w4a4_variants: tuple[str, ...],
    w4a16_variants: tuple[str, ...],
    *,
    batch_invariant: bool,
) -> tuple[list[Node], bool]:
    if not w4a4_variants or hardware is None or not hardware.supports("fp4_mma"):
        return nodes, False
    nmap = {n.id: n for n in nodes}
    uses = Counter(inp for n in nodes for inp in n.inputs)
    q_groups = _collect_nvfp4_groups(
        nodes, nmap, hardware, (*w4a4_variants, *w4a16_variants), frozenset(w4a4_variants),
        batch_invariant=batch_invariant,
    )

    if not q_groups:
        return nodes, False

    insert_before: dict[str, list[Node]] = {}
    replace_node: dict[str, tuple[Node, ...]] = {}
    rewire_lhs: dict[str, str] = {}
    retired: set[str] = set()

    for (lhs_id, per_tensor), consumers in q_groups.items():
        lhs = nmap[lhs_id]
        rule = consumers[0][1]
        k = logical_type(lhs.type).shape[1].fixed_value
        qid = _fresh_id(f"{lhs_id}_nvfp4_q", existing_ids)
        hint: dict[str, object] = {
            "fusion_kind": "quantize_nvfp4",
            "encoding": "nvfp4",
            "per_tensor_scale": per_tensor,
            "groups_per_cta": int(rule.extra_param("quant_groups_per_tile", 64)),
            "quant_num_warps": int(rule.extra_param("quant_num_warps", 4)),
        }
        is_swiglu = (
            lhs.op == "builtin.fused_region"
            and (lhs.attrs.get("schedule_hint") or {}).get("fusion_kind") in ("swiglu", "scaled_swiglu")
            and lhs_id not in protected
            and uses[lhs_id] == len(consumers)
        )
        if is_swiglu:
            operands = tuple(nmap[operand] for operand in lhs.inputs)
            sw_region = lhs.attrs["region"]
            sw_ops = tuple(n for n in sw_region.nodes if n.op != "builtin.var")
            sw_out = next(n for n in sw_ops if n.id == sw_region.region.outputs[0])
            q_body = make_node(f"{qid}_q", "tensors.quantize", (sw_out,), attrs={"encoding": "nvfp4"})
            sw_hint = lhs.attrs.get("schedule_hint") or {}
            hint.update({
                "swiglu": True,
                "scaled_swiglu": len(operands) == 2,
                "gate_first": bool(sw_hint.get("gate_first", True)),
                "half_width": k,
            })
            q_node = _build_region_node(
                qid, operands, (*sw_ops, q_body), (q_body.id,),
                pattern="norm_quant", schedule_hint=hint, metadata=lhs.metadata,
            )
            replace_node[lhs_id] = (q_node,)
            retired.add(lhs_id)
        else:
            lhs_var = Node(lhs.id, "builtin.var", (), lhs.type, attrs={"name": lhs.id})
            q_body = make_node(f"{qid}_q", "tensors.quantize", (lhs_var,), attrs={"encoding": "nvfp4"})
            q_node = _build_region_node(
                qid, (lhs,), (q_body,), (q_body.id,),
                pattern="norm_quant", schedule_hint=hint, metadata=lhs.metadata,
            )
            insert_before.setdefault(consumers[0][0], []).append(q_node)
        for mm_id, _ in consumers:
            rewire_lhs[mm_id] = qid

    out: list[Node] = []
    for node in nodes:
        if node.id in replace_node:
            out.extend(replace_node[node.id])
            continue
        if node.id in retired:
            continue
        if node.id in insert_before:
            out.extend(insert_before[node.id])
        if node.id in rewire_lhs:
            out.append(replace(node, inputs=(rewire_lhs[node.id], *node.inputs[1:])))
        else:
            out.append(node)
    return out, True


def _rewire_paired_glu_region(node: Node, q_node: Node, nmap: Mapping[str, Node]) -> Node:
    old_lhs_id = node.inputs[0]
    wg, wu = nmap[node.inputs[1]], nmap[node.inputs[2]]
    region = node.attrs["region"]
    body_ops: list[Node] = []
    for child in region.nodes:
        if child.op == "builtin.var":
            continue
        if child.op == "math.matmul" and child.inputs and child.inputs[0] == old_lhs_id:
            attrs = {k: v for k, v in child.attrs.items() if k != "activation_quantization"}
            body_ops.append(replace(child, inputs=(q_node.id, *child.inputs[1:]), attrs=attrs))
        else:
            body_ops.append(child)
    return _build_region_node(
        node.id, (q_node, wg, wu), tuple(body_ops), region.region.outputs,
        pattern=str(node.attrs.get("pattern", "matmul_epilogue")),
        schedule_hint=dict(node.attrs.get("schedule_hint") or {}),
        metadata=node.metadata,
    )


def _collect_q8_1_users(
    nodes: list[Node],
    nmap: Mapping[str, Node],
    hardware,
    q8_variants: tuple[str, ...],
    dp4a_variants: tuple[str, ...],
) -> dict[str, list[tuple[str, object | None]]]:
    allowed = (*q8_variants, *dp4a_variants)
    q8_set = frozenset(q8_variants)
    q_users: dict[str, list[tuple[str, object | None]]] = {}
    for node in nodes:
        hint = node.attrs.get("schedule_hint") or {}
        if node.op == "builtin.fused_region" and hint.get("fusion_kind") == "paired_glu":
            lhs = nmap[node.inputs[0]]
            if not isinstance(lhs.type, QuantizedTensorType):
                q_users.setdefault(lhs.id, []).append((node.id, None))
            continue
        if (
            node.op != "math.matmul" or has_ops(node.attrs)
            or node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
        ):
            continue
        lhs, rhs = nmap[node.inputs[0]], nmap[node.inputs[1]]
        if isinstance(lhs.type, QuantizedTensorType) or not _is_single_owner_float(lhs.type):
            continue
        if rhs.op != "tensors.quantize" or _quant_encoding_name(rhs) != "iq4_xs":
            continue
        lhs_t, out_t = logical_type(lhs.type), logical_type(node.type)
        if (
            not isinstance(lhs_t, TensorType) or lhs_t.rank != 2
            or not lhs_t.shape[1].is_fixed or not out_t.shape[1].is_fixed
        ):
            continue
        tokens_dim, width_dim = out_t.shape
        k, width = lhs_t.shape[1].fixed_value, width_dim.fixed_value
        if k % 512 != 0:
            continue
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        rule = lookup_schedule_rule(
            hardware,
            ScheduleProblem(
                "matmul", m=m_max, n=width, k=k, dtype=lhs_t.dtype,
                weight_encoding="iq4_xs", activation_encoding="q8_1",
            ),
            allowed_variants=allowed,
        )
        if rule is None or rule.variant not in q8_set:
            continue
        req_tile, num_warps = rule.candidate.tile_n, rule.candidate.num_warps
        tile_n = next((t for t in (req_tile, 8, 4, 2, 1) if width % t == 0 and t <= req_tile and t >= num_warps), None)
        if tile_n is None or tile_n % num_warps != 0:
            continue
        q_users.setdefault(lhs.id, []).append((node.id, rule))
    return q_users


def _try_fuse_rms_norm_q8(
    lhs_id: str, lhs: Node, qid: str, nodes: list[Node], nmap: Mapping[str, Node],
    pos: Mapping[str, int], uses: Counter[str], protected: set[str],
    existing_ids: set[str], retired: set[str], supported_kinds: Collection[str],
    *, emit_norm_out: bool = False,
) -> tuple[Node, tuple[Node, ...], tuple[str, ...]] | None:
    norm_parts = extract_rms_norm_parts(lhs, nmap)
    if norm_parts is None:
        return None
    src, weight, norm_ops, norm_out, norm_hint = norm_parts
    src_t, lhs_t = logical_type(src.type), logical_type(lhs.type)
    if (
        not isinstance(src_t, TensorType) or src_t.rank != 2
        or src_t.dtype != DType.BFLOAT16 or not src_t.shape[1].is_fixed
    ):
        return None
    if emit_norm_out and (
        not isinstance(lhs_t, TensorType) or lhs_t.dtype != DType.BFLOAT16 or norm_out.type != lhs.type
    ):
        return None
    k = src_t.shape[1].fixed_value
    warps = 8 if k % 1024 == 0 else (4 if k % 512 == 0 else 0)
    if warps == 0:
        return None
    q_body = make_node(f"{qid}_q", "tensors.quantize", (norm_out,), attrs={"encoding": "q8_1"})
    add_parts = (
        unpack_plain_bf16_add(src, src.type, protected, nmap, uses)
        if (
            "add_rms_norm_q8_1" in supported_kinds
            and src.id not in retired
            and all(other.id == lhs_id or src.id not in other.inputs for other in nodes[pos[src.id] + 1 : pos[lhs_id]])
        )
        else None
    )
    if add_parts is not None:
        a0, a1, add_body, extra_dead = add_parts
        fused_id = _fresh_id(f"{qid}_fused", existing_ids)
        out_ids = (q_body.id, add_body.id, norm_out.id) if emit_norm_out else (q_body.id, add_body.id)
        fused = _build_region_node(
            fused_id, (a0, a1, weight), (add_body, *norm_ops, q_body), out_ids,
            pattern="norm_quant",
            schedule_hint={
                "fusion_kind": "add_rms_norm_q8_1", "encoding": "q8_1",
                **norm_hint, "compute_num_warps": warps,
            },
            metadata=lhs.metadata,
        )
        get_q = Node(qid, "builtin.get_item", (fused.id,), q_body.type, attrs={"index": 0})
        get_res = Node(src.id, "builtin.get_item", (fused.id,), src.type, attrs={"index": 1})
        if emit_norm_out:
            get_norm = Node(
                lhs_id, "builtin.get_item", (fused.id,), lhs.type,
                attrs={"index": 2}, metadata=lhs.metadata,
            )
            return get_q, (fused, get_q, get_res, get_norm), (src.id, *extra_dead)
        return get_q, (fused, get_q, get_res), (lhs_id, src.id, *extra_dead)
    if emit_norm_out:
        fused_id = _fresh_id(f"{qid}_fused", existing_ids)
        fused = _build_region_node(
            fused_id, (src, weight), (*norm_ops, q_body), (q_body.id, norm_out.id),
            pattern="norm_quant",
            schedule_hint={
                "fusion_kind": "rms_norm_q8_1", "encoding": "q8_1",
                **norm_hint, "compute_num_warps": warps,
            },
            metadata=lhs.metadata,
        )
        get_q = Node(qid, "builtin.get_item", (fused.id,), q_body.type, attrs={"index": 0})
        get_norm = Node(lhs_id, "builtin.get_item", (fused.id,), lhs.type, attrs={"index": 1}, metadata=lhs.metadata)
        return get_q, (fused, get_q, get_norm), ()
    fused = _build_region_node(
        qid, (src, weight), (*norm_ops, q_body), (q_body.id,),
        pattern="norm_quant",
        schedule_hint={
            "fusion_kind": "rms_norm_q8_1", "encoding": "q8_1",
            **norm_hint, "compute_num_warps": warps,
        },
        metadata=lhs.metadata,
    )
    return fused, (fused,), (lhs_id,)


def _hoist_q8_1(
    nodes: list[Node], hardware, protected: set[str], hard_protected: set[str],
    existing_ids: set[str], supported_kinds: Collection[str],
    q8_variants: tuple[str, ...], dp4a_variants: tuple[str, ...],
) -> tuple[list[Node], bool]:
    if not q8_variants or hardware is None or not hardware.supports("dp4a"):
        return nodes, False
    nmap = {n.id: n for n in nodes}
    pos = {n.id: idx for idx, n in enumerate(nodes)}
    uses = Counter(inp for n in nodes for inp in n.inputs)
    q_users = _collect_q8_1_users(nodes, nmap, hardware, q8_variants, dp4a_variants)
    if not q_users:
        return nodes, False

    insert_before: dict[str, list[Node]] = {}
    replace_node: dict[str, tuple[Node, ...]] = {}
    rewire_consumer: dict[str, Node] = {}
    retired: set[str] = set()

    for lhs_id, consumers in q_users.items():
        lhs = nmap[lhs_id]
        rule = next((r for _, r in consumers if r is not None), None)
        q_warps = int(rule.extra_param("quant_num_warps", 4)) if rule is not None else 4
        exact_div = bool(rule.extra_param("exact_div", False)) if rule is not None else False
        qid = _fresh_id(f"{lhs_id}_q8_1", existing_ids)
        can_fuse = lhs_id not in protected and uses[lhs_id] == len(consumers)
        can_fuse_norm = lhs_id not in hard_protected and lhs_id not in retired
        emit_norm_out = not can_fuse
        fused_norm = (
            _try_fuse_rms_norm_q8(
                lhs_id, lhs, qid, nodes, nmap, pos, uses, protected, existing_ids, retired, supported_kinds,
                emit_norm_out=emit_norm_out,
            )
            if can_fuse_norm and "rms_norm_q8_1" in supported_kinds
            else None
        ) or (
            try_fuse_dual_rms_norm_q8(
                lhs_id, lhs, qid, nmap, uses, protected, retired, supported_kinds, extract_rms_norm_parts,
            )
            if can_fuse
            else None
        )
        if fused_norm is not None:
            q_value_node, emitted, dead = fused_norm
            replace_node[lhs_id] = emitted
            retired.update(dead)
        else:
            lhs_var = Node(lhs.id, "builtin.var", (), lhs.type, attrs={"name": lhs.id})
            q_body = make_node(f"{qid}_q", "tensors.quantize", (lhs_var,), attrs={"encoding": "q8_1"})
            q_value_node = _build_region_node(
                qid, (lhs,), (q_body,), (q_body.id,),
                pattern="norm_quant",
                schedule_hint={
                    "fusion_kind": "quantize_q8_1", "encoding": "q8_1",
                    "exact_div": exact_div, "compute_num_warps": q_warps,
                },
                metadata=lhs.metadata,
            )
            insert_before.setdefault(consumers[0][0], []).append(q_value_node)
        for consumer_id, _ in consumers:
            rewire_consumer[consumer_id] = q_value_node

    out: list[Node] = []
    for node in nodes:
        if node.id in replace_node:
            out.extend(replace_node[node.id])
            continue
        if node.id in retired:
            continue
        if node.id in insert_before:
            out.extend(insert_before[node.id])
        if node.id in rewire_consumer:
            q_node = rewire_consumer[node.id]
            if node.op == "builtin.fused_region":
                out.append(_rewire_paired_glu_region(node, q_node, nmap))
            else:
                attrs = {k: v for k, v in node.attrs.items() if k != "activation_quantization"}
                out.append(replace(node, inputs=(q_node.id, *node.inputs[1:]), attrs=attrs))
        else:
            out.append(node)
    if "gqa_decode_fused_q8" in supported_kinds:
        out, _ = fuse_gqa_q8_regions(out, protected)
    if "gdn_fused_q8" in supported_kinds:
        out, _ = fuse_gdn_q8_regions(out, protected, existing_ids, _fresh_id)
    return out, True


def form_quantized_activation_regions(
    module: IRModule, hardware, *, supported_kinds: Collection[str],
    w4a4_variants: tuple[str, ...] = (), w4a16_variants: tuple[str, ...] = (),
    q8_variants: tuple[str, ...] = (), dp4a_variants: tuple[str, ...] = (),
    policy_evaluator: Callable[[str, tuple[Node, ...]], bool] | None = None,
) -> IRModule:
    """Hoist dynamic NVFP4/Q8_1 activation quantization and fuse producers in high-level IR."""
    del policy_evaluator
    if module.dialect in ("tir", "semantic_tir", "bufferized_tir") or hardware is None:
        return module
    from flagmega.compiler.ops.fused.fuse_nvfp4_5d import fuse_nvfp4_5d_regions
    from flagmega.compiler.ops.fused.fuse_skinny_nvfp4 import fuse_skinny_nvfp4_regions

    module = fuse_skinny_nvfp4_regions(module, hardware, supported_kinds)
    module = fuse_nvfp4_5d_regions(module, hardware, supported_kinds)
    hard_protected = {v for fn in module.functions for v in fn.parameters}
    hard_protected.update(p.owner for p in module.selection_points if p.kind == "tir")
    protected = set(hard_protected) | {v for fn in module.functions for v in fn.outputs}
    existing_ids = {n.id for n in module.nodes}
    nodes = list(module.nodes)
    changed = False
    if "q6_k_split" in supported_kinds or "quantize_q8_1" in supported_kinds:
        nodes = decouple_unused_gdn_projection_input(nodes)
        changed = any(before is not after for before, after in zip(module.nodes, nodes, strict=True))
    if "q6_k_split" in supported_kinds:
        nodes, fused_norm = fuse_q6_split_norms(nodes, protected)
        changed |= fused_norm

    if "norm_router" in supported_kinds:
        nodes, fused_router = fuse_router_norms(nodes, protected, existing_ids, _fresh_id)
        changed |= fused_router

    if "quantize_nvfp4" in supported_kinds and w4a4_variants:
        nodes, c1 = _hoist_nvfp4(
            nodes, hardware, protected, existing_ids, w4a4_variants, w4a16_variants,
            batch_invariant=is_transactional_verify(module.metadata),
        )
        changed |= c1
    if {"rms_norm_nvfp4", "rms_norm_gate_nvfp4"}.intersection(supported_kinds):
        nodes, fused_norm = fuse_rms_norm_nvfp4(
            nodes, protected, existing_ids, supported_kinds, _fresh_id, extract_rms_norm_parts,
        )
        changed |= fused_norm
    if "rms_norm_concat" in supported_kinds:
        nodes, fused_pack = fuse_rms_norm_concat(
            nodes, hard_protected, existing_ids, supported_kinds, _fresh_id, extract_rms_norm_parts,
            module=module,
        )
        changed |= fused_pack
    if "quantize_q8_1" in supported_kinds and q8_variants:
        nodes, c2 = _hoist_q8_1(
            nodes, hardware, protected, hard_protected, existing_ids, supported_kinds, q8_variants, dp4a_variants,
        )
        changed |= c2
    if not changed:
        return module
    kept_ids = {n.id for n in nodes}
    points = tuple(p for p in module.selection_points if p.owner in kept_ids)
    valid_pids = {p.id for p in points}
    selections = tuple(s for s in module.selections if s.point_id in valid_pids)
    return verify_module(replace(module, nodes=tuple(nodes), selection_points=points, selections=selections))


__all__ = ["form_quantized_activation_regions"]
