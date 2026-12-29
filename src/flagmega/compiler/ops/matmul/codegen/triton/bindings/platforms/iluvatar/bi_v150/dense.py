# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton dense corex."""

from __future__ import annotations

from math import prod

from flagmega.compiler.core.codegen.triton.families.bindings.common import _tensor_type
from flagmega.compiler.core.codegen.triton.layout.single_owner import corex_complete_view, corex_token_rows
from flagmega.errors import CodegenError
from flagmega.ir import DType, VectorType, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

_COREX_BF16_DOT_SHAPES = {(2048, 12288), (4096, 2048), (2048, 8192)}


_COREX_PACKED_PROJECTION_SHAPES = _COREX_BF16_DOT_SHAPES | {
    (8192, 256), (8192, 264), (256, 8192), (2048, 128), (2048, 512), (2048, 2048), (2048, 248320),
}


# Numerical A/B control for the x=1/b diagnostic. Set False to restore dot.
_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC = True


_COREX_PREFILL_GEMV_SHAPES = frozenset({
    (2048, 12288), (4096, 2048), (2048, 8192), (256, 8192),
})


# Tunable M-tile for CoreX x=1/b dynamic prefill packed row-GEMV (1 disables M-tiling).
_COREX_PREFILL_GEMV_BM = 2


_COREX_ROUTER_TILES = 16


def _corex_prefill_gemv_bm(k, n, rows, tile_n):
    if (
        not _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC
        or rows.is_fixed
        or rows.maximum is None
        or rows.maximum < 2
        or tile_n != 64
        or (k, n) not in _COREX_PREFILL_GEMV_SHAPES
    ):
        return 1
    bm = _COREX_PREFILL_GEMV_BM
    if type(bm) is not int or bm < 1:
        raise CodegenError("CoreX prefill row-GEMV M tile must be a positive integer.")
    return bm


def corex_router_recipe(source, weight, result, attrs, parameters):
    """Compute the independent GEMV tasks for a complete router."""
    if not all(corex_complete_view(value) for value in (source, weight, result)):
        return None
    source, weight, result = (value.tensor for value in (source, weight, result))
    if (source.rank != 2 or attrs.get("transpose_a") or attrs.get("transpose_b") is not True
            or attrs.get("post_ops") or attrs.get("pre_ops") or attrs.get("fused_reduce")
            or attrs.get("round_product")
            or tuple(attrs.get("lhs_axes", ())) or tuple(attrs.get("rhs_axes", ())) != (0,)
            or tuple(attrs.get("output_axes", ())) != (1, 1)
            or tuple(attrs.get("output_lanes", ())) != (2, 4)
            or parameters.get("tile_n") != 16 or parameters.get("block_k") != 128):
        return None
    rows = source.shape[0]
    if (not corex_token_rows(rows)
            or source != tensor_type(DType.BFLOAT16, (rows, 2048))
            or weight != tensor_type(VectorType(DType.BFLOAT16, (8,)), (32, 2048))
            or result != tensor_type(VectorType(DType.FLOAT32, (2, 4)), (rows, 32))):
        return None
    tasks = _COREX_ROUTER_TILES if rows.is_fixed else rows * _COREX_ROUTER_TILES
    return TaskLaunchRecipe(tasks, 1, "ordinary")


def _configure_corex_router_launch(raw, call, source, weight, result):
    parameters = raw["parameters"]
    operands = tuple(_tensor_type(abi) for abi in (source, weight, result))
    recipe = corex_router_recipe(*operands, raw["semantic_attrs"], parameters)
    if (raw.get("platform") != "iluvatar" or raw.get("semantic_op") != "math.vectorized_matmul"
            or parameters.get("epilogue", "none") != "none" or call["packed_layout"] is not None
            or call["fusion_post_lines"] or call["host_tensor_descriptor_requests"]
            or recipe is None or parameters["task_mapping"] != recipe.to_data()):
        raise CodegenError("CoreX router tiles require the complete ordinary router task mapping.")
    for abi, operand in zip((source, weight, result), operands, strict=True):
        tensor = operand.tensor
        shape = tuple(axis.maximum for axis in tensor.shape)
        dtype = tensor.dtype
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar_dtype = dtype.elem_type if lanes else dtype
        lane_count = prod(lanes)
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["logical_shape"]) != shape
                or abi["scalar_dtype"] != scalar_dtype.value
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != lane_count
                or tuple(abi["scalar_storage_strides"]) != (shape[1] * lane_count, lane_count)
                or tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")):
            raise CodegenError("CoreX router tiles require complete dense physical views.")
    if (call["local_k_capacity"] != 2048 or call["local_n_capacity"] != 256
            or call["local_m_capacity"] != 1 and call.get("active_m") != "dim_tokens"):
        raise CodegenError("CoreX router tiles require complete dense token rows.")
    call.update(
        projection_n_tiles=_COREX_ROUTER_TILES,
        task_launch_recipe=recipe.to_data(),
        requires_task_launch=True,
    )
