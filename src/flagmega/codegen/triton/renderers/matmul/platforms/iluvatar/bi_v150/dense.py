# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton dense corex."""

from __future__ import annotations

from math import prod

from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_token_rows
from flagmega.codegen.triton.renderers.common import _bounded_vector_tile, _scalar_last_axis_domain, _tensor_type
from flagmega.errors import CodegenError, IRSchemaError
from flagmega.ir import DistributedType, DType, Placement, VectorType, is_fully_replicated, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import DimVar, ceil_div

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


def corex_packed_projection_tiles(source, weight, result, tile_n):
    """Compute the launch domain of a complete packed projection."""
    owner = Placement((1,), "x", "b")
    if any(not isinstance(value, DistributedType) or value.placement != owner or not is_fully_replicated(value)
           for value in (source, weight, result)):
        return None
    source, weight, result = (value.tensor for value in (source, weight, result))
    if (any(value.rank != 2 for value in (source, weight, result))
            or source.dtype != DType.BFLOAT16
            or not isinstance(weight.dtype, VectorType)
            or weight.dtype.elem_type != DType.BFLOAT16 or weight.dtype.lanes != (8, 2, 8)):
        return None
    rows, k_dim = source.shape
    output_rows, n_dim = result.shape
    result_dtype = result.dtype
    lanes = result_dtype.lane_count if isinstance(result_dtype, VectorType) else 1
    dtype = result_dtype.elem_type if isinstance(result_dtype, VectorType) else result_dtype
    if (rows != output_rows or not k_dim.is_fixed or not n_dim.is_fixed
            or not (rows.value == 1 or isinstance(rows, DimVar) and rows.name == "tokens"
                    and rows.minimum is not None and rows.maximum is not None
                    and 1 <= rows.minimum <= rows.maximum <= 2048)):
        return None
    k, n = k_dim.fixed_value, n_dim.fixed_value * lanes
    if ((k, n) not in _COREX_PACKED_PROJECTION_SHAPES
            or tuple(axis.value for axis in weight.shape) != (k // 16, n // 8)
            or dtype != (DType.FLOAT32 if n == 248320 else DType.BFLOAT16)
            or n == 248320 and rows.value != 1):
        return None
    use_dot = (
        not rows.is_fixed and rows.maximum >= 32 and (k, n) in _COREX_BF16_DOT_SHAPES
        and not (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and tile_n == 64)
    )
    bm = 32 if use_dot else _corex_prefill_gemv_bm(k, n, rows, tile_n)
    bn = 64 if use_dot else _bounded_vector_tile(tile_n, n, name="DenseMatMul output tile")
    n_tiles = (n + bn - 1) // bn
    work = n_tiles if rows.is_fixed else ceil_div(rows, bm) * n_tiles
    return TaskLaunchRecipe(work, 1, "ordinary"), bm, n_tiles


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
        corex_projection_n_tiles=_COREX_ROUTER_TILES,
        task_launch_recipe=recipe.to_data(),
        requires_task_launch=True,
    )


def _configure_corex_packed_launch(raw, call, source, weight, result):
    tiles = corex_packed_projection_tiles(
        _tensor_type(source), _tensor_type(weight), _tensor_type(result), call["tile_n"],
    )
    if (raw.get("platform") != "iluvatar" or raw.get("semantic_op") != "ftt.packed_matmul"
            or raw["parameters"].get("packed_layout") != "k_major_n8_k16"
            or raw["parameters"].get("epilogue", "none") != "none"
            or raw["semantic_attrs"].get("fused_reduce") or raw["semantic_attrs"].get("post_ops")
            or call.get("fusion_post_lines") or call["host_tensor_descriptor_requests"]
            or tiles is None):
        raise CodegenError("CoreX packed projection tasks require complete, unfused BF16 projections.")
    recipe, bm, n_tiles = tiles
    mapping = raw["parameters"].get("task_mapping")
    try:
        selected_recipe = TaskLaunchRecipe.from_data(mapping)
    except IRSchemaError as error:
        raise CodegenError("CoreX packed projection tasks require a valid ordinary task mapping.") from error
    prefill_bf16 = bool(call.get("corex_prefill_bf16"))
    use_gemv_m_tiled = (
        not prefill_bf16
        and bm > 1
        and _COREX_PREFILL_ROW_GEMV_DIAGNOSTIC
        and call["tile_n"] == 64
        and (call["global_k_size"], call["global_n_size"]) in _COREX_PREFILL_GEMV_SHAPES
        and bool(raw.get("corex_dynamic"))
        and call.get("active_m") == "dim_tokens"
        and call["local_m_capacity"] >= 2
        and all(abi["scalar_dtype"] == "bfloat16" for abi in (source, weight, result))
    )
    if (
        selected_recipe != recipe
        or (prefill_bf16 and (bm != 32 or (_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC and call["tile_n"] == 64)))
        or (not prefill_bf16 and bm > 1 and not use_gemv_m_tiled)
        or (call["local_m_capacity"] != 1 and call.get("active_m") != "dim_tokens")
        or call["local_k_capacity"] != call["global_k_size"]
        or call["local_n_capacity"] != call["global_n_size"]
        or any(
            tuple(abi["storage_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
            or tuple(abi["scalar_storage_strides"]) != (
                abi["local_capacity_shape"][1] * abi["scalar_lane_count"], abi["scalar_lane_count"]
            )
            for abi in (source, weight, result)
        )
    ):
        raise CodegenError("CoreX packed projection tasks require dense CHIP-local rows and matching tile geometry.")
    if use_gemv_m_tiled:
        if (
            any(
                tuple(abi["logical_coordinate_expressions"]) != ("local_coord_0", "local_coord_1")
                for abi in (source, weight, result)
            )
            or any(
                "dense_local_m" in str(call[key])
                for key in ("global_n", "global_k", "weight_offset")
            )
        ):
            raise CodegenError("CoreX M-tiled packed GEMV requires row-independent weight and feature coordinates.")
        rows = []
        for row in range(bm):
            coordinate = f"dense_local_m_{row}"
            row_source = _scalar_last_axis_domain(
                source, "dense_local_k_offsets", owner="DenseMatMul lhs", row_coordinate=coordinate,
            )
            row_result = _scalar_last_axis_domain(
                result, "dense_local_n_offsets", owner="DenseMatMul result", row_coordinate=coordinate,
            )
            rows.append({
                "index": row,
                "source_offset": row_source["offset"],
                "source_active": row_source["active"],
                "result_offset": row_result["offset"],
                "result_active": row_result["active"],
            })
        call["corex_prefill_gemv_bm"] = bm
        call["corex_prefill_gemv_rows"] = tuple(rows)
    call.update(
        corex_projection_n_tiles=n_tiles,
        task_launch_recipe=recipe.to_data(),
        requires_task_launch=True,
    )
