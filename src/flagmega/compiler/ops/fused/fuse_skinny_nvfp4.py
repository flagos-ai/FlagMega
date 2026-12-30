# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 Skinny-M (1 <= M <= 15) Row-M deferred-RMS NVFP4 + Split-KV FP8 GQA fusion pass."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping

from flagmega.compiler.ops.fused.fuse_skinny_emit import (
    emit_skinny_dense,
    emit_skinny_euler,
    emit_skinny_geglu,
    emit_skinny_linear,
    emit_skinny_qkv,
    emit_split_kv_gqa,
)
from flagmega.compiler.ops.fused.fuse_skinny_matchers import (
    SkinnyBlock,
    match_skinny_dense_input,
    match_skinny_euler,
    match_skinny_gated_linear,
    match_skinny_geglu,
    match_skinny_qkv,
    match_split_kv_sdpa,
)
from flagmega.compiler.ops.fused.pack_nvfp4_weights import (
    is_nvfp4_weight,
    prune_and_verify,
    recipe_map,
    unpack_adarms,
)
from flagmega.ir.core.model import IRModule, Node
from flagmega.ir.fusion.op_fusion import has_ops

_SKINNY_KINDS = frozenset({
    "split_kv_fp8_gqa",
    "skinny_dense_deferred_nvfp4",
    "skinny_qkv_deferred_rope",
    "skinny_linear_gated_residual_deferred",
    "skinny_geglu_deferred_nvfp4",
    "skinny_adarms_dense_euler",
})


def _hoist_modulation_deps(
    target_node: Node, hidden_pos: int, nmap: Mapping[str, Node], pos: Mapping[str, int],
    hoisted: dict[str, Node],
) -> bool:
    if pos[target_node.id] < hidden_pos or target_node.id in hoisted:
        return True
    if target_node.op not in ("tensors.slice", "tensors.reshape", "distributed.sharded_view"):
        return False
    for inp in target_node.inputs:
        if not _hoist_modulation_deps(nmap[inp], hidden_pos, nmap, pos, hoisted):
            return False
    hoisted[target_node.id] = target_node
    return True


def _discover_blocks(
    nodes: list[Node], nmap: Mapping[str, Node], recipes: Mapping[str, tuple[Node, ...]],
    users: Mapping[str, list[Node]], uses: Counter[str], protected: set[str], pos: Mapping[str, int],
) -> list[SkinnyBlock]:
    adarms_users: dict[str, list[Node]] = defaultdict(list)
    for n in nodes:
        if (
            n.op == "math.matmul" and not has_ops(n.attrs) and n.attrs.get("transpose_b")
            and is_nvfp4_weight(nmap[n.inputs[1]], nmap)
        ):
            adarms_users[n.inputs[0]].append(n)
    blocks: list[SkinnyBlock] = []
    claimed: set[str] = set()
    for adarms_id, members in adarms_users.items():
        if len(members) == 3 and uses[adarms_id] == 3:
            ap = unpack_adarms(nmap[adarms_id], nmap, uses, protected)
            if ap is not None:
                blk = match_skinny_qkv(ap, members, nmap, users, uses, protected, pos)
                if blk is not None:
                    blocks.append(blk)
                    claimed.update(blk.dead_ids)
                    claimed.update(blk.output_ids)
    matchers = (
        lambda n: match_skinny_geglu(n, nmap, users, uses, protected),
        lambda n: match_skinny_gated_linear(n, nmap, uses, protected),
        lambda n: match_skinny_dense_input(n, nmap, recipes, uses, protected),
        lambda n: match_skinny_euler(n, nmap, recipes, uses, protected),
    )
    for matcher in matchers:
        for n in nodes:
            if n.id in claimed:
                continue
            blk = matcher(n)
            if blk is not None and not (set(blk.dead_ids) & claimed) and not (set(blk.dead_ids) & protected):
                blocks.append(blk)
                claimed.update(blk.dead_ids)
                claimed.update(blk.output_ids)
    o_proj_ids = {b.payload["proj"].id for b in blocks if b.kind == "skinny_linear_gated_residual_deferred"}
    for n in nodes:
        if n.op == "nn.scaled_dot_product_attention" and n.id not in claimed:
            blk = match_split_kv_sdpa(n, nmap, users, uses, protected, o_proj_ids)
            if blk is not None:
                blocks.append(blk)
                claimed.update(blk.dead_ids)
                claimed.update(blk.output_ids)
    return blocks


def _plan_handoffs(
    blocks: list[SkinnyBlock], nmap: Mapping[str, Node], pos: Mapping[str, int],
):
    by_output = {b.output_ids[0]: b for b in blocks if len(b.output_ids) == 1}
    handoff_prod: dict[str, tuple[SkinnyBlock, tuple[Node, ...]]] = {}
    handoff_cons: dict[str, SkinnyBlock] = {}
    hoist_before: dict[str, list[Node]] = defaultdict(list)
    hoisted_ids: set[str] = set()
    for blk in blocks:
        if blk.kind not in ("skinny_qkv_deferred_rope", "skinny_geglu_deferred_nvfp4", "skinny_adarms_dense_euler"):
            continue
        prod = by_output.get(blk.payload["x"].id)
        if prod is None or prod.kind not in ("skinny_dense_deferred_nvfp4", "skinny_linear_gated_residual_deferred"):
            continue
        if prod.anchor_id in handoff_prod:
            continue
        hoisted: dict[str, Node] = {}
        if blk.kind != "skinny_adarms_dense_euler" and not (
            _hoist_modulation_deps(blk.payload["scale"], pos[prod.anchor_id], nmap, pos, hoisted)
            and _hoist_modulation_deps(blk.payload["shift"], pos[prod.anchor_id], nmap, pos, hoisted)
        ):
            continue
        handoff_prod[prod.anchor_id] = (blk, tuple(hoisted.values()))
        handoff_cons[blk.anchor_id] = prod
        for h in sorted(hoisted.values(), key=lambda nd: pos[nd.id]):
            if h.id not in hoisted_ids:
                hoist_before[prod.anchor_id].append(h)
                hoisted_ids.add(h.id)
    return handoff_prod, handoff_cons, hoist_before, hoisted_ids


def _filter_active_blocks(
    blocks: list[SkinnyBlock],
    handoff_prod: Mapping[str, tuple[SkinnyBlock, tuple[Node, ...]]],
    handoff_cons: Mapping[str, SkinnyBlock],
) -> list[SkinnyBlock]:
    active = list(blocks)
    while True:
        active_anchors = {b.anchor_id for b in active}
        nvfp4_prods = {
            b.output_ids[0] for b in active
            if (b.kind == "split_kv_fp8_gqa" and b.payload["emit_nvfp4"]) or b.kind == "skinny_geglu_deferred_nvfp4"
        }
        fp8_qkv_outputs = {
            oid
            for b in active
            if (
                b.kind == "skinny_qkv_deferred_rope"
                and b.anchor_id in handoff_cons
                and handoff_cons[b.anchor_id].anchor_id in active_anchors
                and b.payload["fp8_out"]
            )
            for oid in b.output_ids
        }
        next_active = [
            b for b in active if (
                (
                    b.kind in ("skinny_qkv_deferred_rope", "skinny_geglu_deferred_nvfp4")
                    and b.anchor_id in handoff_cons
                    and handoff_cons[b.anchor_id].anchor_id in active_anchors
                )
                or (b.kind == "skinny_linear_gated_residual_deferred" and b.payload["act"].id in nvfp4_prods)
                or (
                    b.kind == "skinny_dense_deferred_nvfp4"
                    and b.anchor_id in handoff_prod
                    and handoff_prod[b.anchor_id][0].anchor_id in active_anchors
                )
                or b.kind == "skinny_adarms_dense_euler"
                or (b.kind == "split_kv_fp8_gqa" and b.payload["q"].id in fp8_qkv_outputs)
            )
        ]
        if len(next_active) == len(active):
            break
        active = next_active
    active_anchors = {b.anchor_id for b in active}
    active_sdpa_ids = {b.payload["sdpa"].id for b in active if b.kind == "split_kv_fp8_gqa"}
    for b in active:
        if b.kind == "skinny_qkv_deferred_rope" and b.payload["sdpa_id"] not in active_sdpa_ids:
            b.payload["fp8_out"] = False
    for prod_id in [pid for pid, (cons, _) in handoff_prod.items() if cons.anchor_id not in active_anchors]:
        if isinstance(handoff_prod, dict):
            del handoff_prod[prod_id]
    return active


def _emit_skinny_block(
    node: Node, blk: SkinnyBlock,
    handoff_prod: Mapping[str, tuple[SkinnyBlock, tuple[Node, ...]]],
    handoff_cons: Mapping[str, SkinnyBlock],
    nmap: dict[str, Node], existing: set[str], out_nodes: list[Node],
    def_q: dict[str, str], def_psq: dict[str, str], rewritten: dict[str, Node],
) -> None:
    if blk.kind == "skinny_dense_deferred_nvfp4":
        emit_skinny_dense(node, blk, handoff_prod[blk.anchor_id][0], nmap, existing, out_nodes, def_q, def_psq)
    elif blk.kind == "skinny_qkv_deferred_rope":
        emit_skinny_qkv(node, blk, handoff_cons[blk.anchor_id], nmap, existing, out_nodes, def_q, def_psq, rewritten)
    elif blk.kind == "split_kv_fp8_gqa":
        emit_split_kv_gqa(node, blk, nmap, existing, out_nodes, rewritten)
    elif blk.kind == "skinny_geglu_deferred_nvfp4":
        emit_skinny_geglu(node, blk, handoff_cons[blk.anchor_id], nmap, existing, out_nodes, def_q, def_psq, rewritten)
    elif blk.kind == "skinny_linear_gated_residual_deferred":
        emit_skinny_linear(
            node, blk, handoff_prod.get(blk.anchor_id), nmap, existing, out_nodes, def_q, def_psq, rewritten,
        )
    elif blk.kind == "skinny_adarms_dense_euler":
        emit_skinny_euler(node, blk, handoff_cons.get(blk.anchor_id), nmap, existing, out_nodes, def_psq)


def fuse_skinny_nvfp4_regions(
    module: IRModule, hardware, supported_kinds: Collection[str],
) -> IRModule:
    """Fuse structural 1 <= M <= 15 AdaRMS + NVFP4 + Split-KV FP8 GQA chains."""
    if hardware is None or not hardware.supports("fp4_mma") or not (set(supported_kinds) >= _SKINNY_KINDS):
        return module

    nodes = list(module.nodes)
    nmap = {n.id: n for n in nodes}
    pos = {n.id: i for i, n in enumerate(nodes)}
    recipes = recipe_map(module)
    users: dict[str, list[Node]] = defaultdict(list)
    uses: Counter[str] = Counter()
    for n in nodes:
        for inp in n.inputs:
            users[inp].append(n)
            uses[inp] += 1
    protected = {value for fn in module.functions for value in (*fn.parameters, *fn.outputs)}
    protected.update(p.owner for p in module.selection_points if p.kind == "tir")

    blocks = _discover_blocks(nodes, nmap, recipes, users, uses, protected, pos)
    if not blocks:
        return module
    handoff_prod, handoff_cons, hoist_before, hoisted_ids = _plan_handoffs(blocks, nmap, pos)
    active = _filter_active_blocks(blocks, handoff_prod, handoff_cons)
    if not active:
        return module

    existing = set(nmap)
    retired: set[str] = set()
    for blk in active:
        retired.update(blk.dead_ids)
        if blk.kind == "skinny_qkv_deferred_rope":
            retired.update(oid for oid in blk.output_ids if oid != blk.anchor_id)
    by_anchor = {b.anchor_id: b for b in active}
    def_q: dict[str, str] = {}
    def_psq: dict[str, str] = {}
    rewritten: dict[str, Node] = {}
    out_nodes: list[Node] = []

    for node in nodes:
        if node.id in retired or node.id in hoisted_ids:
            continue
        if node.id in hoist_before:
            out_nodes.extend(hoist_before[node.id])
        blk = by_anchor.get(node.id)
        if blk is None:
            out_nodes.append(node)
            continue
        _emit_skinny_block(node, blk, handoff_prod, handoff_cons, nmap, existing, out_nodes, def_q, def_psq, rewritten)
    return prune_and_verify(module, out_nodes)


__all__ = ["fuse_skinny_nvfp4_regions"]
