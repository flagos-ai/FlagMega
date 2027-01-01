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
from flagmega.ir import TupleType, logical_type

_FAMILY = "dense_matmul_residual"
_STREAMED = "split_n_pdl"


def _streamed_geometry(width, reduction, *, stats_tile):
    return (
        256 <= width < reduction and width % 2 == 0
        and 6144 <= reduction <= 16384 and reduction % 1024 == 0 and stats_tile in (None, 2)
    )


def _complete_dense_row(binding, shape):
    abi = binding["abi"]
    return (
        _static_shape(abi, "local_capacity_shape") == shape
        and tuple(abi["scalar_storage_strides"]) == (shape[-1], 1)
        and abi.get("scalar_dtype") == "bfloat16"
        and abi.get("owner_count") == 1
        and abi.get("coordinate_space") == "canonical_global"
        and tuple(abi.get("logical_coordinate_expressions", ())) == ("local_coord_0", "local_coord_1")
    )


@register_fused_region_provider("dense_projection_residual")
def propose_dense_residual_region(node, context, hint):
    implementations = context.implementations(_FAMILY, node=node)
    if not implementations:
        return None
    output_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
    width = logical_type(output_type).shape[-1].fixed_value
    projection = next(op for op in node.attrs["region"].nodes if op.op == "math.matmul")
    source = context.module.node_map[projection.inputs[0]]
    reduction = logical_type(source.type).shape[-1].fixed_value
    if context.module.metadata.get("nvidia_pdl") and _streamed_geometry(
        width, reduction, stats_tile=hint.get("stats_tile"),
    ):
        native = tuple(impl for impl in implementations if impl.variant == _STREAMED)
        if native:
            return propose_ragged(
                node, context, _FAMILY, width, tile=native[0].parameters["tile_n"], implementations=native,
            )
    implementations = tuple(impl for impl in implementations if impl.variant == "split_n_gemv")
    proposal = DenseMatmulCandidateProvider().propose(replace(projection, metadata=node.metadata), context)
    params = {"tile_n": 4, "block_k": 2048, "compute_num_warps": 8}
    if proposal is not None:
        candidate = next(item for item in proposal.candidates if item.id == proposal.default_candidate)
        if candidate.parameters["variant"] == "split_n_gemv":
            for key in (*params, "eviction_policy"):
                if key in candidate.parameters:
                    params[key] = candidate.parameters[key]
    if "stats_tile" in hint:
        params["tile_n"] = hint["stats_tile"]
    return propose_ragged(
        node, context, _FAMILY, width, tile=params["tile_n"],
        implementations=implementations, semantic_parameters=params,
    )


@register_builtin_family_encoder(_FAMILY, category="matmul")
def dense_residual_call(raw):
    inputs = _flattened_buffers(raw, "inputs")
    outputs = _flattened_buffers(raw, "outputs")
    attrs = raw["semantic_attrs"]
    with_stats = "stats_tile" in attrs
    if (raw["variant"] not in ("split_n_gemv", _STREAMED) or len(inputs) != 3
            or len(outputs) != (2 if with_stats else 1)):
        raise CodegenError("Dense residual requires a projection with one residual operand.")
    source, weight, residual = inputs
    result = outputs[0]
    tile = _split_n_gemv_call(raw, operands=(source, weight, None, result))
    abi = residual["abi"]
    access = _scalar_last_axis_domain(abi, "_fm_n", owner="Split-N GEMV residual")
    if (_static_shape(abi, "logical_shape") != (1, tile["n"]) or access["capacity"] != tile["n"]
            or abi["scalar_dtype"] != "bfloat16" or not tile["low_precision"]):
        raise CodegenError("Dense residual requires a complete scalar BF16 row.")
    if with_stats:
        stats = outputs[1]
        stats_abi = stats["abi"]
        extent, remainder = divmod(tile["n"], tile["tile_n"])
        if (remainder or attrs["stats_tile"] != tile["tile_n"] or stats_abi["scalar_dtype"] != "float32"
                or _static_shape(stats_abi, "logical_shape") != (1, extent)
                or _static_shape(stats_abi, "local_capacity_shape") != (1, extent)
                or stats_abi["scalar_storage_strides"][-1] != 1):
            raise CodegenError("Dense residual square sums require one complete FP32 output per projection tile.")
        tile["stats_out"] = _pointer(stats)
    if (raw["variant"] == _STREAMED and tile["tile_n"] == 2 and tile["block_k"] == 1024
            and raw["parameters"].get("compute_num_warps") == 4
            and raw["parameters"].get("pdl_weight_preload") == 3
            and _streamed_geometry(tile["n"], tile["k"], stats_tile=attrs.get("stats_tile"))):
        k, n = tile["k"], tile["n"]
        dense_rows = ((source, (1, k)), (weight, (n, k)), (residual, (1, n)), (result, (1, n)))
        if (weight["actual"] in raw.get("readonly_inputs", ())
                and int(weight["abi"].get("alignment_bytes", 1)) >= 16
                and all(_complete_dense_row(value, shape) for value, shape in dense_rows)):
            tile.update(handles_pdl=True, pipelined_dense_residual=True)
    return {
        **tile, "residual": _pointer(residual), "residual_offset": access["offset"],
        "handles_pdl": (
            tile.get("handles_pdl", False)
            or (raw["parameters"].get("pdl_weight_preload") == 1
                and weight["actual"] in raw.get("readonly_inputs", ()))
        ),
        "residual_active": access["active"], "residual_first": raw["semantic_attrs"]["residual_first"],
    }
