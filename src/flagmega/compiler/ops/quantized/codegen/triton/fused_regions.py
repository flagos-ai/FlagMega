# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused-region Triton candidate providers lowering to quantized kernels."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.quantized.codegen.triton.select import quantized_weight_parameters
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, QuantizedTensorType, TupleType, logical_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import ceil_div


@register_fused_region_provider("paired_glu")
def propose_paired_glu_region(node: Node, context, _hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        bind_dp4a_schedule,
        select_scheduled_implementation,
    )

    hardware = getattr(context.target, "hardware", None)
    if hardware is None:
        return None
    x_node, wg_node = context.module.node_map[node.inputs[0]], context.module.node_map[node.inputs[1]]
    lhs_shape = (
        x_node.type.shape if isinstance(x_node.type, QuantizedTensorType) else logical_type(x_node.type).shape
    )
    out = logical_type(node.type)
    tokens_dim, width_dim = out.shape
    k, width = lhs_shape[1].fixed_value, width_dim.fixed_value
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    weight_params = quantized_weight_parameters(wg_node)
    act_enc = x_node.type.encoding.name if isinstance(x_node.type, QuantizedTensorType) else None
    problem = ScheduleProblem(
        "matmul", m=m_max, n=width, k=k, dtype=DType.BFLOAT16,
        weight_encoding=weight_params["encoding"], activation_encoding=act_enc, fusion_role="gate_up_glu",
    )
    impl, rule = select_scheduled_implementation(
        hardware, context.implementations("quantized_matmul", node=node), problem,
        predicate=lambda c: "paired_glu" in c.contract.get("fusion_kinds", ()),
        allow_portable=False,
    )
    if impl is None or rule is None:
        return None
    bound = bind_dp4a_schedule(impl, rule, tokens_dim, width, k, weight_params, require_full_warps=True)
    if bound is None:
        return None
    bound_impl, work, params = bound
    params["task_mapping"] = TaskLaunchRecipe(work, 1, "ordinary").to_data()
    return propose_ragged(
        node, context, "quantized_matmul", work, implementations=(bound_impl,), semantic_parameters=params,
    )


@register_fused_region_provider("quantize_nvfp4")
def propose_quantize_nvfp4_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    impls = context.implementations("quantize_nvfp4", node=node)
    if not impls or not isinstance(node.type, QuantizedTensorType):
        return None
    tokens_dim, k_dim = node.type.shape
    k = k_dim.fixed_value
    per_tensor = bool(hint.get("per_tensor_scale", False))
    rows_per_cta = int(hint.get("rows_per_cta", 8))
    groups_per_tile = int(hint.get("groups_per_tile", 32))
    quant_num_warps = int(hint.get("quant_num_warps", 4))
    work = 1 if per_tensor else ceil_div(tokens_dim, rows_per_cta) * -(-(k // 16) // groups_per_tile)
    return propose_ragged(
        node, context, "quantize_nvfp4", work, implementations=(impls[0],),
        semantic_parameters={
            "rows_per_cta": rows_per_cta, "groups_per_tile": groups_per_tile,
            "compute_num_warps": quant_num_warps, "per_tensor_scale": per_tensor,
        },
    )


@register_fused_region_provider("quantize_q8_1", "rms_norm_q8_1", "add_rms_norm_q8_1")
def propose_quantize_q8_1_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    kind = str(hint.get("fusion_kind", ""))
    impls = context.implementations("quantize_q8_1", node=node)
    impl = next((i for i in impls if kind in i.contract.get("fusion_kinds", ())), None)
    if impl is None:
        return None
    q_t = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    if not isinstance(q_t, QuantizedTensorType):
        return None
    tokens_dim, k_dim = q_t.shape
    k = k_dim.fixed_value
    warps = int(hint.get("compute_num_warps", 4 if kind == "quantize_q8_1" else 8))
    scheme = impl.contract.get("kernel_scheme")
    if kind == "quantize_q8_1":
        work = tokens_dim * -(-(k // 32) // (4 * warps))
        params = {"compute_num_warps": warps, "exact_div": bool(hint.get("exact_div", False))}
    else:
        work = tokens_dim
        params = {"compute_num_warps": warps}
    if scheme is not None:
        params["kernel_scheme"] = scheme
    return propose_ragged(node, context, "quantize_q8_1", work, implementations=(impl,), semantic_parameters=params)


__all__ = [
    "propose_paired_glu_region",
    "propose_quantize_nvfp4_region",
    "propose_quantize_q8_1_region",
]
