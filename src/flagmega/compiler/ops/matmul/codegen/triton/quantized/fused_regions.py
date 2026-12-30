# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused-region Triton candidate providers lowering to quantized matmul kernels."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.matmul.codegen.triton.quantized.schedule import bind_dp4a_schedule
from flagmega.compiler.ops.tensor.codegen.triton.quantize import quantized_weight_parameters
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, Node, QuantizedTensorType, logical_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


@register_fused_region_provider("paired_glu")
def propose_paired_glu_region(node: Node, context, _hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import select_scheduled_implementation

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


__all__ = [
    "propose_paired_glu_region",
]
