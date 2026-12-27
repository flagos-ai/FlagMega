# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hoist shared Q8_1 activation quantization and fuse paired IQ4_XS Gate+Up SwiGLU."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir import (
    Candidate,
    DimConst,
    DistributedType,
    DType,
    IRModule,
    Node,
    SelectionPoint,
    SelectionRecord,
    TensorType,
    TupleType,
    logical_type,
)
from flagmega.ir.schemas.execution_mesh import ExecutionMesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.passes.tir.lowering.lower_q8_1_fusions import fuse_rms_norm_q8_nodes


def _q8_output_type(lhs_type):
    lhs = logical_type(lhs_type)
    tokens, k_dim = lhs.shape
    k = k_dim.fixed_value
    packed_tensor = TensorType(DType.UINT8, (tokens, DimConst(k)))
    scales_tensor = TensorType(DType.FLOAT32, (tokens, DimConst(k // 32)))
    if isinstance(lhs_type, DistributedType):
        return TupleType((replace(lhs_type, tensor=packed_tensor), replace(lhs_type, tensor=scales_tensor)))
    return TupleType((packed_tensor, scales_tensor))


def _rewrite_q8_distribution(old_params: Mapping, q_type: TupleType) -> dict[str, object]:
    params = dict(old_params)
    if isinstance(params.get("distribution"), Mapping):
        dist = dict(params["distribution"])
        in_types = list(dist["input_types"])
        in_types[0] = q_type
        dist["input_types"] = tuple(in_types)
        params["distribution"] = dist
    return params


def _select_q8_matmul_rule(node: Node, lhs_node: Node, hardware, q8_variant: str, dp4a_variant: str):
    old_params = dict(node.attrs.get("parameters", {}))
    if old_params.get("encoding") != "iq4_xs":
        return None
    lhs, out = logical_type(lhs_node.type), logical_type(node.type)
    if (
        not isinstance(lhs, TensorType) or lhs.rank != 2
        or lhs.dtype not in (DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32)
        or not lhs.shape[1].is_fixed or not out.shape[1].is_fixed
    ):
        return None
    tokens_dim, width_dim = out.shape
    k, width = lhs.shape[1].fixed_value, width_dim.fixed_value
    if k % 512 != 0:
        return None
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    rule = lookup_schedule_rule(
        hardware,
        ScheduleProblem(
            "matmul", m=m_max, n=width, k=k, dtype=lhs.dtype,
            weight_encoding="iq4_xs", activation_encoding="q8_1",
        ),
        allowed_variants=(q8_variant, dp4a_variant),
    )
    if rule is None or rule.variant != q8_variant:
        return None
    req_tile, num_warps = rule.candidate.tile_n, rule.candidate.num_warps
    tile_n = next((t for t in (req_tile, 8, 4, 2, 1) if width % t == 0 and t <= req_tile and t >= num_warps), None)
    if tile_n is None or tile_n % num_warps != 0:
        return None
    return old_params, tokens_dim, k, width, rule, tile_n, num_warps


def lower_q8_1_activations(
    module: IRModule,
    hardware,
    *,
    dp4a_variant: str,
    q8_variant: str,
    glu_variant: str,
    quant_variant: str,
    policy_version: str,
    rms_q8_variant: str | None = None,
    add_rms_q8_variant: str | None = None,
    quant_requires: tuple[str, ...] = ("ptx",),
) -> IRModule:
    """Hoist shared Q8_1 activation quantization and fuse (add+)RMSNorm+Q8_1."""
    if hardware is None or not hardware.supports("dp4a"):
        return module
    dp4a_candidate = f"tir.quantized_matmul.{dp4a_variant}"
    q8_candidate = f"tir.quantized_matmul.{q8_variant}"
    glu_candidate = f"tir.quantized_matmul.{glu_variant}" if glu_variant else ""
    quant_candidate = f"tir.quantize_q8_1.{quant_variant}"

    node_map = module.node_map
    existing_ids = set(node_map)
    quant_by_input: dict[str, tuple[str, TupleType]] = {}
    new_nodes: list[Node] = []
    new_points: list[SelectionPoint] = []
    new_selections: list[SelectionRecord] = []
    updated_points: dict[str, SelectionPoint] = {}
    updated_selections: dict[str, SelectionRecord] = {}
    changed = False

    def _ensure_q8_input(
        lhs_id: str, lhs_node: Node, old_params: Mapping, k: int, tokens_dim, q_warps: int, exact_div: bool,
    ):
        if lhs_id in quant_by_input:
            return quant_by_input[lhs_id]
        qid, suffix = f"{lhs_id}_q8_1", 1
        while qid in existing_ids:
            qid, suffix = f"{lhs_id}_q8_1_{suffix}", suffix + 1
        existing_ids.add(qid)
        q_type = _q8_output_type(lhs_node.type)
        quant_by_input[lhs_id] = (qid, q_type)
        tiles_k = -(-(k // 32) // (4 * q_warps))
        q_params: dict[str, object] = {
            "family": "quantize_q8_1", "variant": quant_variant, "compute_num_warps": q_warps,
            "exact_div": exact_div, "task_mapping": TaskLaunchRecipe(tokens_dim * tiles_k, 1, "ordinary").to_data(),
        }
        dist = old_params.get("distribution")
        if isinstance(dist, Mapping):
            q_params["distribution"] = {
                "placement": dist["placement"], "input_types": (lhs_node.type,), "output_type": q_type,
            }
        q_facts = {"required_codegen_backend": "triton", "requires": quant_requires}
        new_nodes.append(Node(
            id=qid, op="tir.kernel", inputs=(lhs_id,), type=q_type,
            attrs={
                "semantic_op": "tensors.quantize", "semantic_attrs": {"encoding": "q8_1"},
                "candidate": quant_candidate, "parameters": q_params, "facts": q_facts,
            },
            metadata={
                "execution_mesh": ExecutionMesh.dynamic().to_data(),
                "kernel_program_kind": "ordinary", "lowered_from": "tensors.quantize",
            },
        ))
        point_id = f"tir.{qid}"
        new_points.append(SelectionPoint(
            id=point_id, owner=qid, kind="tir",
            candidates=(Candidate(quant_candidate, q_params, q_facts),), default_candidate=quant_candidate,
        ))
        new_selections.append(SelectionRecord(
            point_id=point_id, candidate_id=quant_candidate, origin="default-policy",
            policy=policy_version, rationale="Hoist shared Q8_1 activation quantization for IQ4_XS DP4A.",
        ))
        return qid, q_type

    for node in module.nodes:
        cand = node.attrs.get("candidate") if node.op == "tir.kernel" else None
        if cand == glu_candidate and glu_candidate:
            lhs_id = node.inputs[0]
            lhs_node = node_map[lhs_id]
            if isinstance(logical_type(lhs_node.type), TupleType):
                new_nodes.append(node)
                continue
            lhs, out = logical_type(lhs_node.type), logical_type(node.type)
            old_params = dict(node.attrs.get("parameters", {}))
            k = lhs.shape[1].fixed_value
            qid, q_type = _ensure_q8_input(lhs_id, lhs_node, old_params, k, out.shape[0], 4, False)
            glu_params = _rewrite_q8_distribution(old_params, q_type)
            glu_attrs = {**node.attrs, "parameters": glu_params}
            new_nodes.append(replace(node, inputs=(qid, *node.inputs[1:]), attrs=glu_attrs))
            point_id = f"tir.{node.id}"
            glu_facts = dict(node.attrs.get("facts", {}))
            updated_points[point_id] = SelectionPoint(
                id=point_id, owner=node.id, kind="tir",
                candidates=(Candidate(glu_candidate, glu_params, glu_facts),), default_candidate=glu_candidate,
            )
            updated_selections[point_id] = SelectionRecord(
                point_id=point_id, candidate_id=glu_candidate, origin="default-policy",
                policy=policy_version, rationale="Bind hoisted Q8_1 activations to paired IQ4_XS SwiGLU kernel.",
            )
            changed = True
            continue
        if cand != dp4a_candidate:
            new_nodes.append(node)
            continue
        lhs_id = node.inputs[0]
        lhs_node = node_map[lhs_id]
        matched = _select_q8_matmul_rule(node, lhs_node, hardware, q8_variant, dp4a_variant)
        if matched is None:
            new_nodes.append(node)
            continue
        old_params, tokens_dim, k, width, rule, tile_n, num_warps = matched
        qid, q_type = _ensure_q8_input(
            lhs_id, lhs_node, old_params, k, tokens_dim,
            int(rule.extra_param("quant_num_warps", 4)), bool(rule.extra_param("exact_div", False)),
        )
        q8_params = {
            **_rewrite_q8_distribution(old_params, q_type), "variant": q8_variant,
            "dp4a_tile_n": tile_n, "dp4a_num_warps": num_warps, "compute_num_warps": num_warps,
            "simt_k128_order": bool(rule.extra_param("simt_k128_order", k <= 6144)),
            "task_mapping": TaskLaunchRecipe(tokens_dim * (width // tile_n), 1, "ordinary").to_data(),
        }
        if rule.candidate.maxnreg is not None:
            q8_params["maxnreg"] = rule.candidate.maxnreg
        else:
            q8_params.pop("maxnreg", None)
        q8_attrs = {**node.attrs, "candidate": q8_candidate, "parameters": q8_params}
        new_nodes.append(replace(node, inputs=(qid, *node.inputs[1:]), attrs=q8_attrs))
        point_id = f"tir.{node.id}"
        q8_facts = dict(node.attrs.get("facts", {}))
        updated_points[point_id] = SelectionPoint(
            id=point_id, owner=node.id, kind="tir",
            candidates=(Candidate(q8_candidate, q8_params, q8_facts),), default_candidate=q8_candidate,
        )
        updated_selections[point_id] = SelectionRecord(
            point_id=point_id, candidate_id=q8_candidate, origin="default-policy",
            policy=policy_version, rationale="Selected zero-SMEM IQ4_XS DP4A over hoisted Q8_1 activations.",
        )
        changed = True

    if not changed:
        return module

    fn_outputs = {out_id for fn in module.functions for out_id in fn.outputs}
    final_nodes = list(new_nodes)
    retired: set[str] = set()
    if rms_q8_variant:
        final_nodes, retired_rn = fuse_rms_norm_q8_nodes(
            final_nodes, fn_outputs,
            quant_candidate=quant_candidate,
            rms_q8_variant=rms_q8_variant,
            add_rms_q8_variant=add_rms_q8_variant,
            policy_version=policy_version,
            updated_points=updated_points,
            updated_selections=updated_selections,
        )
        retired |= retired_rn

    kept_nodes = tuple(final_nodes)
    points = tuple(
        updated_points.get(p.id, p) for p in module.selection_points if p.owner not in retired
    ) + tuple(updated_points.get(p.id, p) for p in new_points if p.owner not in retired)
    valid_pids = {p.id for p in points}
    selections = tuple(
        updated_selections.get(s.point_id, s) for s in module.selections if s.point_id in valid_pids
    ) + tuple(updated_selections.get(s.point_id, s) for s in new_selections if s.point_id in valid_pids)
    return replace(module, nodes=kept_nodes, selection_points=points, selections=selections)
