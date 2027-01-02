# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace reservations for quantized matmul and fused Q6_K Triton kernels."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (
    register_workspace_calculator,
)
from flagmega.ir import DType
from flagmega.ir.types.distributed_inference import tensor_of


@register_workspace_calculator("quantized_matmul", "q6_k_swiglu", "q6_k_split", "q6_k_residual")
def _reserve_quantized_matmul_workspaces(*, family, variant, module, node, workspace, **_):
    if variant in (
        "sm90_q6_k_projection", "c220_q4_vocab", "c220_q4_prepared_projection", "c220_q4_narrow",
        "sm90_iq4_xs_prepared",
    ):
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        workspace("prepared_value", DType.FLOAT32, (lhs.shape[-1].fixed_value,), 128)
    elif variant == "sm90_q5_k_ds4_prepared":
        k = tensor_of(module.node_map[node.inputs[0]].type).shape[-1].fixed_value
        workspace("prepared_value", DType.INT32, (k,), 128)
        workspace("prepared_group_values", DType.FLOAT16, (k // 16,), 128)
    elif variant == "sm120_q6_k_dp4a":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        m_max = lhs.shape[0].fixed_value if lhs.shape[0].is_fixed else (lhs.shape[0].maximum or 1)
        k = lhs.shape[-1].fixed_value
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT16, (groups * (k // 4),), 128)
    elif variant == "sm120_q6_k_int8_mma":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        k = lhs.shape[-1].fixed_value
        if family == "q6_k_split":
            n = sum(tensor_of(f).shape[-1].fixed_value for f in node.type.fields)
        else:
            out = tensor_of(node.type)
            n = out.shape[-1].fixed_value * (2 if family == "q6_k_swiglu" else 1)
        workspace("dense_value", DType.UINT8, (lhs.shape[0], k * 2), 128)
        workspace("dense_weight", DType.UINT8, (n, k * 2), 128)
    elif variant == "sm120_q8_dp4a_m8":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        m_max = lhs.shape[0].fixed_value if lhs.shape[0].is_fixed else (lhs.shape[0].maximum or 1)
        k = lhs.shape[-1].fixed_value
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT32, (groups * (k // 4),), 128)
    elif variant == "sm120_q8_int8_mma":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        out = tensor_of(node.type)
        k = lhs.shape[-1].fixed_value
        n = out.shape[-1].fixed_value
        segs = k // 2048
        workspace("hc_x_i8", DType.UINT8, (lhs.shape[0], k), 128)
        workspace("hc_x_sc", DType.FLOAT32, (lhs.shape[0], segs), 128)
        workspace("hc_w_i8", DType.UINT8, (n, k), 128)
        workspace("hc_w_sc", DType.FLOAT32, (n, segs), 128)
