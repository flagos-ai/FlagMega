# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and bind the norm plus router projection region."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import select_scheduled_implementation
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _pointer, _static_shape
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import DType, logical_type


@register_fused_region_provider("norm_router")
def propose_norm_router(node, context, hint):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
    from flagmega.ir.types.dim_expr import ceil_div

    hw = getattr(context.target, "hardware", None)
    norm, logits = (logical_type(field) for field in node.type.fields)
    tokens, k = norm.shape
    experts = logits.shape[1].fixed_value
    problem = ScheduleProblem(
        "matmul", m=tokens.maximum, n=experts, k=k.fixed_value, dtype=DType.BFLOAT16, fusion_role="norm_router",
    )
    impl, rule = select_scheduled_implementation(hw, context.implementations("norm_router", node=node), problem)
    if rule is None or impl is None:
        return None
    rows = rule.candidate.tile_n
    if rows != rule.candidate.num_warps:
        return None
    params = {
        "compute_num_warps": rows, "rows": rows, "block_k": rule.candidate.tile_k,
        "epsilon": hint["epsilon"], "weight_bias": hint["weight_bias"],
    }
    work = tokens * ceil_div(experts, rows)
    return propose_ragged(node, context, "norm_router", work, implementations=(impl,), semantic_parameters=params)


@register_builtin_family_encoder("norm_router")
def encode_norm_router(raw):
    source, gamma, weight = (item["buffers"][0] for item in raw["inputs"])
    norm, logits = (item["buffers"][0] for item in raw["outputs"])
    _, k = _static_shape(norm["abi"], "local_capacity_shape")
    _, experts = _static_shape(logits["abi"], "local_capacity_shape")
    return {
        "source": _pointer(source), "gamma": _pointer(gamma), "weight": _pointer(weight),
        "norm": _pointer(norm), "logits": _pointer(logits), "tokens": emit_active_extent(norm["abi"], 0),
        "x_stride": source["abi"]["scalar_storage_strides"][0],
        "norm_stride": norm["abi"]["scalar_storage_strides"][0],
        "out_stride": logits["abi"]["scalar_storage_strides"][0],
        "k": k, "padded_k": 1 << (k - 1).bit_length(), "experts": experts,
        **{key: raw["parameters"][key] for key in ("rows", "block_k", "epsilon", "weight_bias")},
    }
