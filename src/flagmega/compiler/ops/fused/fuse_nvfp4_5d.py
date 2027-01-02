# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 NVFP4-5D (128 < M <= 640) high-level fusion pass."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping
from dataclasses import replace

from flagmega.compiler.ops.fused.fuse_nvfp4_5d_emit import (
    emit_geglu_5d,
    emit_linear_5d,
    emit_qkv_5d,
    emit_splitk_res_norm_5d,
    s_rows_for_m,
)
from flagmega.compiler.ops.fused.fuse_nvfp4_5d_matchers import (
    PrefixBlock,
    is_5d_nvfp4_matmul,
    match_geglu_5d,
    match_linear_5d,
    match_qkv_5d,
)
from flagmega.compiler.ops.fused.fuse_structured_regions import _build_region_node
from flagmega.compiler.ops.fused.pack_nvfp4_weights import fresh_id, prune_and_verify, recipe_map
from flagmega.ir.core.builder import make_node
from flagmega.ir.core.model import DType, IRModule, Node, tensor_type
from flagmega.ir.fusion.op_fusion import has_ops

_PREFIX_5D_KINDS = frozenset({
    "norm_quantize_nvfp4",
    "quantize_nvfp4_5d",
    "nvfp4_qkv",
    "nvfp4_geglu",
    "nvfp4_linear_epilogue",
    "nvfp4_splitk_residual_norm",
})


def _make_ag_const(
    global_scale: float, template_node: Node, existing: set[str], out_nodes: list[Node], cache: dict[float, Node],
) -> Node:
    mult = 1.0 / global_scale
    if mult in cache:
        return cache[mult]
    sc = make_node(
        fresh_id(f"nvfp4_5d_ag_{int(round(global_scale))}", existing),
        "builtin.splat_const",
        (),
        attrs={"result_type": tensor_type(DType.FLOAT32, (1,)), "value": mult},
    )
    out_nodes.append(sc)
    if hasattr(template_node.type, "placement"):
        from flagmega.ir.types.distributed_inference import broadcast_type

        sc = make_node(
            fresh_id(f"{sc.id}_dist", existing), "distributed.sharded_view", (sc,),
            attrs={"new_type": broadcast_type(tensor_type(DType.FLOAT32, (1,)), template_node.type.placement)},
        )
        out_nodes.append(sc)
    cache[mult] = sc
    return sc


def _discover_prefix_blocks(
    nodes: list[Node], nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
    users: Mapping[str, list[Node]], uses: Counter[str], protected: set[str], pos: Mapping[str, int],
) -> list[PrefixBlock]:
    by_lhs: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        if is_5d_nvfp4_matmul(n, nmap) is not None:
            by_lhs[n.inputs[0]].append(n)
    blocks: list[PrefixBlock] = []
    claimed: set[str] = set()
    for lhs_id, members in by_lhs.items():
        if len(members) in (2, 3):
            blk = match_qkv_5d(nmap[lhs_id], members, nmap, recipes, users, uses, protected, pos)
            if blk is not None and not (set(blk.dead_ids) & claimed):
                blocks.append(blk)
                claimed.update(blk.dead_ids)
                claimed.update(blk.output_ids)
    for n in nodes:
        if n.id not in claimed and n.op == "math.mul":
            blk = match_geglu_5d(n, nmap, users, uses, protected)
            if blk is not None and not (set(blk.dead_ids) & claimed):
                blocks.append(blk)
                claimed.update(blk.dead_ids)
                claimed.update(blk.output_ids)
    for n in nodes:
        if n.id not in claimed and is_5d_nvfp4_matmul(n, nmap) is not None:
            blk = match_linear_5d(n, nmap, recipes, users, uses, protected, pos)
            if blk is not None and not (set(blk.dead_ids) & claimed):
                blocks.append(blk)
                claimed.update(blk.dead_ids)
                claimed.update(blk.output_ids)
    return blocks


def _emit_norm_or_quant_5d(
    src: Node, s_rows: int, nmap: Mapping[str, Node], users: Mapping[str, list[Node]],
    protected: set[str], fused_consumers: set[str], existing: set[str],
) -> tuple[Node, bool]:
    """Fuse ``layer_norm`` / ``rms_norm_cast`` directly to NVFP4-5D, or emit static 5D quantize."""
    all_5d = src.id not in protected and all(u.id in fused_consumers for u in users[src.id])
    if (
        all_5d
        and src.op == "nn.layer_norm"
        and src.attrs.get("variance_mode") is None
        and not has_ops(src.attrs)
        and src.attrs.get("axis", -1) in (-1, 1)
        and src.attrs.get("use_mean", True) is True
    ):
        x, w, b = nmap[src.inputs[0]], nmap[src.inputs[1]], nmap[src.inputs[2]]
        ln = replace(src, id=fresh_id(f"{src.id}_ln", existing), metadata={})
        qn = make_node(fresh_id(f"{src.id}_q5d", existing), "tensors.quantize", (ln,), attrs={"encoding": "nvfp4"})
        fused = _build_region_node(
            fresh_id(f"{src.id}_nq5d", existing), (x, w, b), (ln, qn), (qn.id,),
            pattern="norm_quant",
            schedule_hint={
                "fusion_kind": "norm_quantize_nvfp4", "mode": "layer",
                "nvfp4_scale_rows": s_rows, "global_scale": 1.0,
                "epsilon": float(src.attrs.get("epsilon", 1e-6)), "weight_offset": 0.0,
                "round_before_weight": bool(src.attrs.get("round_before_scale", False)),
                "round_before_bias": False,
            },
            metadata=src.metadata,
        )
        return fused, True
    if all_5d and src.op == "builtin.fused_region":
        hint = src.attrs.get("schedule_hint") or {}
        if hint.get("fusion_kind") == "rms_norm_cast":
            x, w = nmap[src.inputs[0]], nmap[src.inputs[1]]
            r_ops = tuple(n for n in src.attrs["region"].nodes if n.op != "builtin.var")
            r_out = next(n for n in r_ops if n.id == src.attrs["region"].region.outputs[0])
            qn = make_node(
                fresh_id(f"{src.id}_q5d", existing), "tensors.quantize", (r_out,), attrs={"encoding": "nvfp4"},
            )
            fused = _build_region_node(
                fresh_id(f"{src.id}_nq5d", existing), (x, w), (*r_ops, qn), (qn.id,),
                pattern="norm_quant",
                schedule_hint={
                    "fusion_kind": "norm_quantize_nvfp4", "mode": "rms",
                    "nvfp4_scale_rows": s_rows, "global_scale": 1.0,
                    "epsilon": float(hint.get("epsilon", 1e-6)),
                    "weight_offset": float(hint.get("weight_bias", 0.0)),
                    "round_before_weight": False, "round_before_bias": False,
                },
                metadata=src.metadata,
            )
            return fused, True
    qn = make_node(fresh_id(f"{src.id}_q5d", existing), "tensors.quantize", (src,), attrs={"encoding": "nvfp4"})
    fused = _build_region_node(
        fresh_id(f"{src.id}_sq5d", existing), (src,), (qn,), (qn.id,),
        pattern="norm_quant",
        schedule_hint={"fusion_kind": "quantize_nvfp4_5d", "nvfp4_scale_rows": s_rows, "global_scale": 1.0},
        metadata=src.metadata,
    )
    return fused, False


def _plan_5d_activations(
    blocks: list[PrefixBlock], nmap: Mapping[str, Node], users: Mapping[str, list[Node]],
    protected: set[str], existing: set[str],
):
    fused_mm_ids: set[str] = set()
    direct_5d_prods: dict[str, tuple[int, float]] = {}
    for b in blocks:
        m = int(b.payload["m"])
        if b.kind == "nvfp4_qkv":
            fused_mm_ids.update(mm.id for mm in b.payload["members"])
        elif b.kind == "nvfp4_geglu":
            fused_mm_ids.update((b.payload["gate_mm"].id, b.payload["up_mm"].id))
            if b.payload["emit_nvfp4"]:
                direct_5d_prods[b.output_ids[0]] = (128, 8.0)
        else:
            fused_mm_ids.add(b.payload["mm"].id)
            if b.kind == "nvfp4_linear_epilogue" and b.payload["emit_nvfp4"]:
                direct_5d_prods[b.output_ids[0]] = (s_rows_for_m(m), 1.0)
            elif b.kind == "nvfp4_splitk_residual_norm":
                direct_5d_prods[b.payload["norm_out"].id] = (s_rows_for_m(m), 1.0)
    quant_for_act: dict[str, tuple[Node, int, float]] = {}
    replace_norm: dict[str, Node] = {}
    insert_quant_after: dict[str, list[Node]] = defaultdict(list)
    for b in blocks:
        act = b.payload["x"]
        if act.id in direct_5d_prods or act.id in quant_for_act:
            continue
        s_rows = s_rows_for_m(int(b.payload["m"]))
        q_node, replaced = _emit_norm_or_quant_5d(act, s_rows, nmap, users, protected, fused_mm_ids, existing)
        quant_for_act[act.id] = (q_node, s_rows, 1.0)
        if replaced:
            replace_norm[act.id] = q_node
        else:
            insert_quant_after[act.id].append(q_node)
    return direct_5d_prods, quant_for_act, replace_norm, insert_quant_after


def _emit_prefix_block(
    node: Node, blk: PrefixBlock, q_in: Node, ag_in: Node, s_rows_a: int,
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    emitted_ids: set[str], direct_node_map: dict[str, Node], emit_node,
) -> None:
    if blk.kind == "nvfp4_qkv":
        fused, getters = emit_qkv_5d(node, blk, q_in, ag_in, s_rows_a, nmap, existing, out_nodes)
        out_nodes.append(fused)
        emitted_ids.add(fused.id)
        for g in getters:
            emit_node(g)
    elif blk.kind in ("nvfp4_geglu", "nvfp4_linear_epilogue"):
        emit_fn = emit_geglu_5d if blk.kind == "nvfp4_geglu" else emit_linear_5d
        fused = emit_fn(node, blk, q_in, ag_in, s_rows_a, nmap, existing, out_nodes)
        if blk.payload["emit_nvfp4"]:
            direct_node_map[fused.id] = fused
        emit_node(fused)
    elif blk.kind == "nvfp4_splitk_residual_norm":
        fused, getters = emit_splitk_res_norm_5d(node, blk, q_in, ag_in, s_rows_a, nmap, existing, out_nodes)
        out_nodes.append(fused)
        emitted_ids.add(fused.id)
        for g in getters:
            emit_node(g)
        target_n = getters[1] if getters else fused
        nmap[target_n.id] = target_n
        direct_node_map[target_n.id] = target_n


def _block_deps(blk: PrefixBlock) -> tuple[str, ...]:
    p = blk.payload
    if blk.kind == "nvfp4_qkv":
        deps = [mm.inputs[1] for mm in p["members"]]
        if p["has_bias"]:
            deps.extend(b.id for b, _ in p["biases"])
        if p["rope_table"] is not None:
            deps.append(p["rope_table"].id)
        return tuple(deps)
    if blk.kind == "nvfp4_geglu":
        return (p["gate_mm"].inputs[1], p["up_mm"].inputs[1])
    if blk.kind == "nvfp4_linear_epilogue":
        deps = [p["mm"].inputs[1]]
        if p["bias"] is not None:
            deps.append(p["bias"].id)
        if p["residual"] is not None:
            deps.append(p["residual"].id)
        return tuple(deps)
    if blk.kind == "nvfp4_splitk_residual_norm":
        return (p["mm"].inputs[1], p["residual"].id, p["norm_weight"].id)
    return ()


def _block_ready(
    blk: PrefixBlock, direct_5d_prods: Mapping[str, object], direct_node_map: Mapping[str, Node],
    quant_for_act: Mapping[str, tuple[Node, int, float]], emitted_ids: set[str],
) -> bool:
    act = blk.payload["x"]
    act_ready = (
        act.id in direct_node_map if act.id in direct_5d_prods else quant_for_act[act.id][0].id in emitted_ids
    )
    return act_ready and all(d in emitted_ids for d in _block_deps(blk))


def _flush_deferred(
    deferred: list[tuple[str, Node, PrefixBlock | None]],
    replace_norm: Mapping[str, Node],
    direct_5d_prods: Mapping[str, object],
    direct_node_map: Mapping[str, Node],
    quant_for_act: Mapping[str, tuple[Node, int, float]],
    emitted_ids: set[str],
    emit_node,
    emit_blk,
) -> None:
    progressed = True
    while progressed:
        progressed = False
        remaining: list[tuple[str, Node, PrefixBlock | None]] = []
        for kind, dn, dblk in deferred:
            if kind == "node" and all(inp in emitted_ids for inp in dn.inputs):
                emit_node(dn)
                progressed = True
            elif kind == "norm" and all(inp in emitted_ids for inp in replace_norm[dn.id].inputs):
                emit_node(replace_norm[dn.id])
                progressed = True
            elif kind == "blk" and dblk is not None and _block_ready(
                dblk, direct_5d_prods, direct_node_map, quant_for_act, emitted_ids,
            ):
                emit_blk(dn, dblk)
                progressed = True
            else:
                remaining.append((kind, dn, dblk))
        deferred[:] = remaining


def _analyze_uses(module: IRModule, nodes: list[Node]):
    users: dict[str, list[Node]] = defaultdict(list)
    uses: Counter[str] = Counter()
    for n in nodes:
        for inp in n.inputs:
            users[inp].append(n)
            uses[inp] += 1
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    protected.update(p.owner for p in module.selection_points if p.kind == "tir")
    return users, uses, protected


def fuse_nvfp4_5d_regions(
    module: IRModule, hardware, supported_kinds: Collection[str],
) -> IRModule:
    """Fuse structural 128 < M <= 640 NVFP4-5D transformer blocks on SM120."""
    if hardware is None or not hardware.supports("fp4_mma") or not (set(supported_kinds) >= _PREFIX_5D_KINDS):
        return module
    nodes = list(module.nodes)
    nmap = {n.id: n for n in nodes}
    pos = {n.id: i for i, n in enumerate(nodes)}
    recipes = recipe_map(module)
    users, uses, protected = _analyze_uses(module, nodes)
    blocks = _discover_prefix_blocks(nodes, nmap, recipes, users, uses, protected, pos)
    if not blocks:
        return module
    existing = set(nmap)
    direct_5d_prods, quant_for_act, replace_norm, insert_quant_after = _plan_5d_activations(
        blocks, nmap, users, protected, existing,
    )
    retired: set[str] = set()
    for b in blocks:
        retired.update(b.dead_ids)
        if b.kind in ("nvfp4_qkv", "nvfp4_splitk_residual_norm"):
            retired.update(oid for oid in b.output_ids if oid != b.anchor_id)
    by_anchor = {b.anchor_id: b for b in blocks}
    ag_cache: dict[float, Node] = {}
    direct_node_map: dict[str, Node] = {}
    out_nodes: list[Node] = []
    emitted_ids: set[str] = set()

    def _emit_node(emitted_node: Node) -> None:
        nmap[emitted_node.id] = emitted_node
        out_nodes.append(emitted_node)
        emitted_ids.add(emitted_node.id)
        for q_n in insert_quant_after.get(emitted_node.id, ()):
            nmap[q_n.id] = q_n
            out_nodes.append(q_n)
            emitted_ids.add(q_n.id)

    def _emit_blk(anchor_node: Node, blk: PrefixBlock) -> None:
        act = blk.payload["x"]
        if act.id in direct_5d_prods:
            q_in, (s_rows_a, gscale_a) = direct_node_map[act.id], direct_5d_prods[act.id]
        else:
            q_in, s_rows_a, gscale_a = quant_for_act[act.id]
        ag_in = _make_ag_const(gscale_a, anchor_node, existing, out_nodes, ag_cache)
        emitted_ids.add(ag_in.id)
        _emit_prefix_block(
            anchor_node, blk, q_in, ag_in, s_rows_a, nmap, existing, out_nodes,
            emitted_ids, direct_node_map, _emit_node,
        )

    deferred_items: list[tuple[str, Node, PrefixBlock | None]] = []
    flush = lambda: _flush_deferred(  # noqa: E731
        deferred_items, replace_norm, direct_5d_prods, direct_node_map, quant_for_act,
        emitted_ids, _emit_node, _emit_blk,
    )
    for node in nodes:
        if node.id in retired:
            continue
        if node.id in replace_norm:
            if all(inp in emitted_ids for inp in replace_norm[node.id].inputs):
                _emit_node(replace_norm[node.id])
                flush()
            else:
                deferred_items.append(("norm", node, None))
            continue
        blk = by_anchor.get(node.id)
        if blk is None:
            if all(inp in emitted_ids for inp in node.inputs):
                _emit_node(node)
                flush()
            else:
                deferred_items.append(("node", node, None))
        elif _block_ready(blk, direct_5d_prods, direct_node_map, quant_for_act, emitted_ids):
            _emit_blk(node, blk)
            flush()
        else:
            deferred_items.append(("blk", node, blk))
    flush()
    if deferred_items:
        # Joint QKV groupings can introduce a mutual dependency cycle; fall back by dropping QKV blocks.
        if any(b.kind == "nvfp4_qkv" for b in blocks):
            non_qkv = frozenset(supported_kinds) - {"nvfp4_qkv"}
            return fuse_nvfp4_5d_regions(module, hardware, non_qkv) if non_qkv >= _PREFIX_5D_KINDS else module
        return module
    return prune_and_verify(module, out_nodes)


__all__ = ["fuse_nvfp4_5d_regions"]
