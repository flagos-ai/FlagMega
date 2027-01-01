# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton lowering for an ordinary dense projection with a residual epilogue."""

from dataclasses import replace

from flagmega.compiler.core.codegen.triton.families.bindings.common import (
    _pointer,
    _scalar_last_axis_domain,
    _static_shape,
    register_builtin_family_encoder,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _flattened_buffers
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.matmul.codegen.triton.bindings.gemv import _split_n_gemv_call
from flagmega.compiler.ops.matmul.codegen.triton.select import DenseMatmulCandidateProvider
from flagmega.errors import CodegenError
from flagmega.ir import logical_type

_FAMILY = "dense_matmul_residual"


@register_fused_region_provider("dense_projection_residual")
def propose_dense_residual_region(node, context, _hint):
    implementations = context.implementations(_FAMILY, node=node)
    if not implementations:
        return None
    width = logical_type(node.type).shape[-1].fixed_value
    projection = next(op for op in node.attrs["region"].nodes if op.op == "math.matmul")
    proposal = DenseMatmulCandidateProvider().propose(replace(projection, metadata=node.metadata), context)
    params = {"tile_n": 4, "block_k": 2048, "compute_num_warps": 8}
    if proposal is not None:
        candidate = next(item for item in proposal.candidates if item.id == proposal.default_candidate)
        if candidate.parameters["variant"] == "split_n_gemv":
            for key in (*params, "eviction_policy"):
                if key in candidate.parameters:
                    params[key] = candidate.parameters[key]
    return propose_ragged(
        node, context, _FAMILY, width, tile=params["tile_n"],
        implementations=implementations, semantic_parameters=params,
    )


@register_builtin_family_encoder(_FAMILY, category="matmul")
def dense_residual_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    if raw["variant"] != "split_n_gemv" or len(inputs) != 3 or len(outputs) != 1:
        raise CodegenError("Dense residual requires a projection with one residual operand.")
    source, weight, residual = inputs
    (result,) = outputs
    tile = _split_n_gemv_call(raw, operands=(source, weight, None, result))
    abi = residual["abi"]
    access = _scalar_last_axis_domain(abi, "_fm_n", owner="Split-N GEMV residual")
    if (_static_shape(abi, "logical_shape") != (1, tile["n"]) or access["capacity"] != tile["n"]
            or abi["scalar_dtype"] != "bfloat16" or not tile["low_precision"]):
        raise CodegenError("Dense residual requires a complete scalar BF16 row.")
    return {
        **tile, "residual": _pointer(residual), "residual_offset": access["offset"],
        "residual_active": access["active"], "residual_first": raw["semantic_attrs"]["residual_first"],
    }
