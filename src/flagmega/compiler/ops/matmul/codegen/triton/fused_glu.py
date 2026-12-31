# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering for an ordinary dense gate and up projection region."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_n_gemv_call
from flagmega.errors import CodegenError
from flagmega.ir import logical_type


@register_fused_region_provider("paired_dense_glu")
def propose_dense_glu_region(node, context, _hint):
    family = "dense_matmul_glu"
    implementations = tuple(
        impl for impl in context.implementations(family, node=node)
        if "paired_dense_glu" in impl.contract.get("fusion_kinds", ())
    )
    if not implementations:
        return None
    implementation = implementations[0]
    width = logical_type(node.type).shape[-1].fixed_value
    return propose_ragged(
        node, context, family, width, tile=implementation.parameters["tile_n"],
        implementations=(implementation,),
    )


@register_builtin_family_encoder("dense_matmul_glu", category="matmul")
def dense_glu_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    if raw["variant"] != "split_n_gemv" or len(inputs) != 3 or len(outputs) != 1:
        raise CodegenError("Dense GLU requires two projections sharing a single activation.")
    return _split_n_gemv_call(raw, operands=(*inputs, *outputs))
