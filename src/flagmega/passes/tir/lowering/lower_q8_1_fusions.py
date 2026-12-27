# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-Q8_1 hoisting fusions: (add +) RMSNorm + IQ4-ordered Q8_1 quantization."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

from flagmega.ir import (
    Candidate,
    DType,
    Node,
    SelectionPoint,
    SelectionRecord,
    TensorType,
    TupleType,
    logical_type,
)
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _decouple_unused_gdn_projection_input(nodes: list[Node]) -> list[Node]:
    """Rewire unused GDN projection_input when preprojected_gates=True so input_norm can fuse."""
    nmap = {n.id: n for n in nodes}
    out: list[Node] = []
    for node in nodes:
        if (
            node.op == "tir.kernel"
            and node.attrs.get("candidate") == "tir.gated_delta_net.local"
            and len(node.inputs) >= 4
            and node.attrs.get("semantic_attrs", {}).get("preprojected_gates") is True
            and node.attrs.get("semantic_attrs", {}).get("variant") != "kda"
        ):
            proj_node = nmap.get(node.inputs[3])
            if (
                proj_node is not None
                and proj_node.op == "tir.kernel"
                and proj_node.attrs.get("candidate") == "tir.rms_norm.local"
                and nmap[proj_node.inputs[0]].type == proj_node.type
            ):
                new_in = (*node.inputs[:3], proj_node.inputs[0], *node.inputs[4:])
                out.append(replace(node, inputs=new_in))
                continue
        out.append(node)
    return out


def _is_plain_bf16_add(node: Node | None, expected_type, fn_outputs: set[str], nmap: Mapping[str, Node]) -> bool:
    if node is None or node.op != "tir.kernel" or node.id in fn_outputs:
        return False
    if node.attrs.get("candidate") != "tir.elementwise.add.scalar":
        return False
    sem = node.attrs.get("semantic_attrs", {})
    if sem.get("pre_ops") or sem.get("post_ops"):
        return False
    return (
        len(node.inputs) == 2
        and node.type == expected_type
        and nmap[node.inputs[0]].type == expected_type
        and nmap[node.inputs[1]].type == expected_type
    )


def fuse_rms_norm_q8_nodes(
    nodes: list[Node],
    fn_outputs: set[str],
    *,
    quant_candidate: str,
    rms_q8_variant: str,
    add_rms_q8_variant: str | None,
    policy_version: str,
    updated_points: dict[str, SelectionPoint],
    updated_selections: dict[str, SelectionRecord],
) -> tuple[list[Node], set[str]]:
    nodes = _decouple_unused_gdn_projection_input(nodes)
    nmap = {n.id: n for n in nodes}
    pos = {n.id: idx for idx, n in enumerate(nodes)}
    uses = Counter(inp for n in nodes for inp in n.inputs)
    retired: set[str] = set()
    type_rewrites: dict[str, TupleType] = {}
    q8_replacements: dict[str, tuple[Node, ...]] = {}
    rms_cand = f"tir.quantize_q8_1.{rms_q8_variant}"
    add_cand = f"tir.quantize_q8_1.{add_rms_q8_variant}" if add_rms_q8_variant else None

    for node in nodes:
        if node.op != "tir.kernel" or node.attrs.get("candidate") != quant_candidate:
            continue
        rn_id = node.inputs[0]
        rn = nmap.get(rn_id)
        if (
            rn is None or rn.op != "tir.kernel"
            or rn.attrs.get("candidate") != "tir.rms_norm.local"
            or uses[rn_id] != 1 or rn_id in fn_outputs
        ):
            continue
        rn_sem = rn.attrs.get("semantic_attrs", {})
        if rn_sem.get("apply_silu") or rn_sem.get("pre_ops") or rn_sem.get("post_ops"):
            continue
        src_node, w_node = nmap[rn.inputs[0]], nmap[rn.inputs[1]]
        src_t = logical_type(src_node.type)
        if (
            not isinstance(src_t, TensorType) or src_t.rank != 2
            or src_t.dtype != DType.BFLOAT16 or not src_t.shape[1].is_fixed
        ):
            continue
        tokens_dim, k_dim = src_t.shape
        k = k_dim.fixed_value
        warps = 8 if k % 1024 == 0 else (4 if k % 512 == 0 else 0)
        if warps == 0:
            continue

        old_p = dict(node.attrs.get("parameters", {}))
        fused_sem = {
            "encoding": "q8_1",
            "epsilon": float(rn_sem.get("epsilon", 0.0)),
            "weight_bias": float(rn_sem.get("weight_bias", 0.0)),
            "fp32_scale_mul": bool(rn_sem.get("fp32_scale_mul", False)),
        }
        fused_facts = dict(node.attrs.get("facts", {}))

        can_fuse_add = (
            add_cand is not None
            and _is_plain_bf16_add(src_node, src_node.type, fn_outputs, nmap)
            and all(
                other.id == rn_id or src_node.id not in other.inputs
                for other in nodes[pos[src_node.id] + 1 : pos[node.id]]
            )
        )
        if can_fuse_add:
            a0, a1 = nmap[src_node.inputs[0]], nmap[src_node.inputs[1]]
            fused_type = TupleType((*node.type.fields, src_node.type))
            fused_p = {
                **old_p, "family": "quantize_q8_1", "variant": add_rms_q8_variant,
                "compute_num_warps": warps,
                "task_mapping": TaskLaunchRecipe(tokens_dim, 1, "ordinary").to_data(),
            }
            if isinstance(old_p.get("distribution"), Mapping):
                dist = dict(old_p["distribution"])
                dist["input_types"] = (a0.type, a1.type, w_node.type)
                dist["output_type"] = fused_type
                fused_p["distribution"] = dist
            fused_node = replace(
                node, inputs=(a0.id, a1.id, w_node.id), type=fused_type,
                attrs={
                    **node.attrs, "semantic_op": "tir.kernel", "semantic_attrs": fused_sem,
                    "candidate": add_cand, "parameters": fused_p, "facts": fused_facts,
                },
            )
            get_res = Node(
                id=src_node.id, op="builtin.get_item", inputs=(node.id,),
                type=src_node.type, attrs={"index": 2},
            )
            q8_replacements[node.id] = (fused_node, get_res)
            retired.update((rn_id, src_node.id))
            type_rewrites[node.id] = fused_type
            pid = f"tir.{node.id}"
            updated_points[pid] = SelectionPoint(
                id=pid, owner=node.id, kind="tir",
                candidates=(Candidate(add_cand, fused_p, fused_facts),), default_candidate=add_cand,
            )
            updated_selections[pid] = SelectionRecord(
                point_id=pid, candidate_id=add_cand, origin="default-policy",
                policy=policy_version, rationale="Fused single-CTA residual add + RMSNorm + IQ4-ordered Q8_1.",
            )
            continue

        fused_p = {
            **old_p, "family": "quantize_q8_1", "variant": rms_q8_variant,
            "compute_num_warps": warps,
            "task_mapping": TaskLaunchRecipe(tokens_dim, 1, "ordinary").to_data(),
        }
        if isinstance(old_p.get("distribution"), Mapping):
            dist = dict(old_p["distribution"])
            dist["input_types"] = (src_node.type, w_node.type)
            fused_p["distribution"] = dist
        fused_node = replace(
            node, inputs=(src_node.id, w_node.id),
            attrs={
                **node.attrs, "semantic_op": "tir.kernel", "semantic_attrs": fused_sem,
                "candidate": rms_cand, "parameters": fused_p, "facts": fused_facts,
            },
        )
        retired.add(rn_id)
        q8_replacements[node.id] = (fused_node,)
        pid = f"tir.{node.id}"
        updated_points[pid] = SelectionPoint(
            id=pid, owner=node.id, kind="tir",
            candidates=(Candidate(rms_cand, fused_p, fused_facts),), default_candidate=rms_cand,
        )
        updated_selections[pid] = SelectionRecord(
            point_id=pid, candidate_id=rms_cand, origin="default-policy",
            policy=policy_version, rationale="Fused single-CTA RMSNorm + IQ4-ordered Q8_1 quantization.",
        )

    out_nodes: list[Node] = []
    for node in nodes:
        if node.id in q8_replacements:
            out_nodes.extend(q8_replacements[node.id])
            continue
        if node.id in retired:
            continue
        if type_rewrites and node.op == "tir.kernel" and node.inputs and node.inputs[0] in type_rewrites:
            new_t = type_rewrites[node.inputs[0]]
            params = dict(node.attrs.get("parameters", {}))
            if isinstance(params.get("distribution"), Mapping):
                dist = dict(params["distribution"])
                in_types = list(dist["input_types"])
                in_types[0] = new_t
                dist["input_types"] = tuple(in_types)
                params["distribution"] = dist
            node = replace(node, attrs={**node.attrs, "parameters": params})
            pid = f"tir.{node.id}"
            if pid in updated_points:
                old_c = updated_points[pid].candidates[0]
                updated_points[pid] = replace(
                    updated_points[pid], candidates=(replace(old_c, parameters=params),),
                )
        out_nodes.append(node)
    return out_nodes, retired
