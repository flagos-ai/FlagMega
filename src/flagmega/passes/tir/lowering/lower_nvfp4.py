# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split large-M NVFP4 matmuls into shared dynamic activation quant + pure W4A4 MMA."""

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
from flagmega.ir.types.dim_expr import ceil_div


def _quantized_output_type(lhs_type):
    lhs = logical_type(lhs_type)
    tokens, k_dim = lhs.shape
    k = k_dim.fixed_value
    codes_tensor = TensorType(DType.UINT8, (tokens, DimConst(k // 2)))
    scales_tensor = TensorType(DType.UINT8, (tokens, DimConst(k // 16)))
    if isinstance(lhs_type, DistributedType):
        return TupleType((replace(lhs_type, tensor=codes_tensor), replace(lhs_type, tensor=scales_tensor)))
    return TupleType((codes_tensor, scales_tensor))


def lower_nvfp4_activations(
    module: IRModule,
    hardware,
    *,
    fused_variant: str,
    w4a4_variant: str,
    quant_variant: str,
    policy_version: str,
    quant_requires: tuple[str, ...] = ("ptx",),
) -> IRModule:
    """Hoist shared dynamic NVFP4 activation quantization when schedule rules prefer W4A4."""
    if hardware is None or not hardware.supports("fp4_mma"):
        return module
    fused_candidate = f"tir.quantized_matmul.{fused_variant}"
    w4a4_candidate = f"tir.quantized_matmul.{w4a4_variant}"
    quant_candidate = f"tir.quantize_nvfp4.{quant_variant}"
    node_map = module.node_map
    existing_ids = set(node_map)
    quant_by_input: dict[str, str] = {}
    new_nodes: list[Node] = []
    new_points: list[SelectionPoint] = []
    new_selections: list[SelectionRecord] = []
    updated_points: dict[str, SelectionPoint] = {}
    updated_selections: dict[str, SelectionRecord] = {}
    changed = False

    for node in module.nodes:
        if node.op != "tir.kernel" or node.attrs.get("candidate") != fused_candidate:
            new_nodes.append(node)
            continue
        lhs_node = node_map[node.inputs[0]]
        lhs = logical_type(lhs_node.type)
        out = logical_type(node.type)
        if (
            not isinstance(lhs, TensorType)
            or lhs.rank != 2
            or lhs.dtype != DType.BFLOAT16
            or not lhs.shape[1].is_fixed
            or not out.shape[1].is_fixed
        ):
            new_nodes.append(node)
            continue
        tokens_dim, width_dim = out.shape
        k = lhs.shape[1].fixed_value
        width = width_dim.fixed_value
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        if k % 128 != 0:
            new_nodes.append(node)
            continue
        rule = lookup_schedule_rule(
            hardware,
            ScheduleProblem(
                "matmul", m=m_max, n=width, k=k, dtype=lhs.dtype,
                weight_encoding="nvfp4", activation_encoding="nvfp4",
            ),
            allowed_variants=(w4a4_variant, fused_variant),
        )
        if rule is None or rule.variant != w4a4_variant:
            new_nodes.append(node)
            continue
        bm, bn, bk = rule.candidate.tile_m, rule.candidate.tile_n, rule.candidate.tile_k
        if k % bk != 0:
            new_nodes.append(node)
            continue

        lhs_id = node.inputs[0]
        q_type = _quantized_output_type(lhs_node.type)
        if lhs_id not in quant_by_input:
            qid = f"{lhs_id}_nvfp4_q"
            suffix = 1
            while qid in existing_ids:
                qid = f"{lhs_id}_nvfp4_q_{suffix}"
                suffix += 1
            existing_ids.add(qid)
            quant_by_input[lhs_id] = qid

            rows_per_cta = int(rule.extra_param("quant_rows_per_cta", 8))
            groups_per_tile = int(rule.extra_param("quant_groups_per_tile", 32))
            quant_num_warps = int(rule.extra_param("quant_num_warps", 4))
            q_work = ceil_div(tokens_dim, rows_per_cta) * -(-(k // 16) // groups_per_tile)
            q_recipe = TaskLaunchRecipe(q_work, 1, "ordinary").to_data()
            dist = node.attrs.get("parameters", {}).get("distribution")
            q_params = {
                "family": "quantize_nvfp4",
                "variant": quant_variant,
                "rows_per_cta": rows_per_cta,
                "groups_per_tile": groups_per_tile,
                "compute_num_warps": quant_num_warps,
                "task_mapping": q_recipe,
            }
            if isinstance(dist, Mapping):
                q_params["distribution"] = {
                    "placement": dist["placement"],
                    "input_types": (lhs_node.type,),
                    "output_type": q_type,
                }
            q_facts = {"required_codegen_backend": "triton", "requires": quant_requires}
            q_node = Node(
                id=qid,
                op="tir.kernel",
                inputs=(lhs_id,),
                type=q_type,
                attrs={
                    "semantic_op": "tensors.quantize",
                    "semantic_attrs": {"encoding": "nvfp4"},
                    "candidate": quant_candidate,
                    "parameters": q_params,
                    "facts": q_facts,
                },
                metadata={
                    "execution_mesh": ExecutionMesh.dynamic().to_data(),
                    "kernel_program_kind": "ordinary",
                    "lowered_from": "tensors.quantize",
                },
            )
            new_nodes.append(q_node)
            point_id = f"tir.{qid}"
            new_points.append(
                SelectionPoint(
                    id=point_id,
                    owner=qid,
                    kind="tir",
                    candidates=(Candidate(quant_candidate, q_params, q_facts),),
                    default_candidate=quant_candidate,
                )
            )
            new_selections.append(
                SelectionRecord(
                    point_id=point_id,
                    candidate_id=quant_candidate,
                    origin="default-policy",
                    policy=policy_version,
                    rationale="Hoist shared dynamic NVFP4 activation quantization for W4A4 MMA.",
                )
            )

        qid = quant_by_input[lhs_id]
        old_params = dict(node.attrs.get("parameters", {}))
        work = ceil_div(tokens_dim, bm) * -(-width // bn)
        w4a4_params = {
            **old_params,
            "variant": w4a4_variant,
            "tile_m": bm,
            "tile_n": bn,
            "tile_k": bk,
            "mma_tile_m": bm,
            "mma_tile_n": bn,
            "mma_tile_k": bk,
            "mma_num_stages": rule.candidate.num_stages,
            "compute_num_warps": rule.candidate.num_warps,
            "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
        }
        if isinstance(old_params.get("distribution"), Mapping):
            dist = dict(old_params["distribution"])
            in_types = list(dist["input_types"])
            in_types[0] = q_type
            dist["input_types"] = tuple(in_types)
            w4a4_params["distribution"] = dist

        new_attrs = {**node.attrs, "candidate": w4a4_candidate, "parameters": w4a4_params}
        new_nodes.append(replace(node, inputs=(qid, *node.inputs[1:]), attrs=new_attrs))
        point_id = f"tir.{node.id}"
        w4a4_facts = dict(node.attrs.get("facts", {}))
        updated_points[point_id] = SelectionPoint(
            id=point_id,
            owner=node.id,
            kind="tir",
            candidates=(Candidate(w4a4_candidate, w4a4_params, w4a4_facts),),
            default_candidate=w4a4_candidate,
        )
        updated_selections[point_id] = SelectionRecord(
            point_id=point_id,
            candidate_id=w4a4_candidate,
            origin="default-policy",
            policy=policy_version,
            rationale="Selected W4A4 NVFP4 Tensor Core GEMM from schedule rules.",
        )
        changed = True

    if not changed:
        return module

    points = tuple(updated_points.get(p.id, p) for p in module.selection_points) + tuple(new_points)
    selections = tuple(updated_selections.get(s.point_id, s) for s in module.selections) + tuple(new_selections)
    return replace(module, nodes=tuple(new_nodes), selection_points=points, selections=selections)
