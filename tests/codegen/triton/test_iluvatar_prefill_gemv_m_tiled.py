# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit, codegen AST, boundary, and negative tests for CoreX M-tiled prefill row-GEMV."""

from __future__ import annotations

import ast
from copy import deepcopy

import pytest

from flagmega.codegen.triton.renderers.matmul import dense
from flagmega.codegen.triton.renderers.matmul.platforms.iluvatar.bi_v150 import dense as corex_dense
from flagmega.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import CodegenError
from flagmega.ir import DistributedType, DType, Placement, VectorType, tensor_type
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.ir.types.dim_expr import DimVar, ceil_div
from flagmega.ir.types.distributed_type import SBP

OWNER = Placement((1,), "x", "b")
TOKENS = DimVar("tokens", 2, 2048)
BM2_SHAPES = (
    (2048, 12288),
    (4096, 2048),
    (2048, 8192),
    (256, 8192),
)


def _distributed(dtype, shape, *, placement=OWNER, policies=None):
    tensor = tensor_type(dtype, shape)
    axis_policies = (SBP.broadcast(), SBP.broadcast()) if policies is None else policies
    return DistributedType(tensor, axis_policies, placement)


def _qkvz_types(rows, *, k=2048, n=12288, result_lanes=(8,), placement=OWNER):
    source = _distributed(DType.BFLOAT16, (rows, k), placement=placement)
    weight = _distributed(VectorType(DType.BFLOAT16, (8, 2, 8)), (k // 16, n // 8), placement=placement)
    result_dtype = VectorType(DType.BFLOAT16, result_lanes) if result_lanes else DType.BFLOAT16
    result_cols = n // result_lanes[0] if result_lanes else n
    result = _distributed(result_dtype, (rows, result_cols), placement=placement)
    return source, weight, result


def _buffer_abi(dist_type, *, active_rows_expr=None):
    tensor = dist_type.tensor
    dtype = tensor.dtype
    lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
    scalar_dtype = dtype.elem_type.value if lanes else dtype.value
    lane_count = dtype.lane_count if lanes else 1
    capacity_shape = [axis.maximum if isinstance(axis, DimVar) else axis.fixed_value for axis in tensor.shape]
    active_exprs = [
        active_rows_expr if active_rows_expr is not None else str(capacity_shape[0]),
        str(capacity_shape[1]),
    ]
    itemsize = 2 if scalar_dtype == "bfloat16" else 4
    abi = {
        "distributed_type": dist_type.to_data(),
        "coordinate_space": "local",
        "storage": "parameter",
        "storage_kind": "replicated",
        "memory_sharing_scope": "chip",
        "owner_count": 1,
        "placement_owner_count": 1,
        "component_stride_scalar_elements": 0,
        "pool_byte_offset": 0,
        "pool_scope_stride_bytes": 0,
        "logical_shape": list(capacity_shape),
        "logical_shape_data": [axis.to_data() for axis in tensor.shape],
        "local_capacity_shape": list(capacity_shape),
        "active_shape_expressions": active_exprs,
        "logical_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "storage_coordinate_expressions": ["local_coord_0", "local_coord_1"],
        "scalar_dtype": scalar_dtype,
        "scalar_itemsize": itemsize,
        "scalar_lane_shape": list(lanes),
        "scalar_lane_count": lane_count,
        "scalar_storage_strides": [capacity_shape[1] * lane_count, lane_count],
    }
    if active_rows_expr is not None:
        abi["active_shape_data"] = [axis.to_data() for axis in tensor.shape]
    return abi


def _render_iluvatar_packed_gemv(call, *, num_warps=4):
    registry = TritonTemplateRegistry()
    spec = KernelTemplateSpec("dense_matmul", "packed_k_major_gemv", "iluvatar", "bi_v150")
    render_call = {
        **call,
        "symbol": "_flagmega_test_qkvz",
        "family": "dense_matmul",
        "variant": "packed_k_major_gemv",
        "signature": "lhs_ptr, weight_ptr, result_ptr, dim_tokens",
        "internal_grid_barriers": 0,
    }
    rendered = registry.render_kernel(
        spec,
        {
            "render_calls": [render_call],
            "distributed_entry": False,
            "mesh_hierarchy": (1,),
            "num_warps": num_warps,
        },
    )
    return rendered.source


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_corex_packed_projection_tiles_qkvz_dynamic_prefill_bm2(k, n):
    expected_n_tiles = n // 64
    for result_lanes in ((8,), ()):
        source, weight, result = _qkvz_types(TOKENS, k=k, n=n, result_lanes=result_lanes)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles is not None
        recipe, bm, n_tiles = tiles
        assert bm == 2
        assert n_tiles == expected_n_tiles
        assert recipe == TaskLaunchRecipe(ceil_div(TOKENS, 2) * expected_n_tiles, 1, "ordinary")
        assert recipe.grid_upper_bound == (1024 * expected_n_tiles, 1, 1)
        for token_count in (2, 3, 4, 5, 17, 2047, 2048):
            assert recipe.resolve(sm_count=16, runtime_dims={"tokens": token_count}) == (
                (-(-token_count // 2)) * expected_n_tiles, 1, 1,
            )


def test_corex_packed_projection_tiles_decode_and_other_shapes_unchanged():
    for k, n in BM2_SHAPES:
        expected_n_tiles = n // 64
        source, weight, result = _qkvz_types(1, k=k, n=n)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles == (TaskLaunchRecipe(expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles)

    other_shapes = (
        (8192, 256),
        (8192, 264),
        (2048, 128),
        (2048, 512),
        (2048, 2048),
    )
    for k, n in other_shapes:
        source, weight, result = _qkvz_types(TOKENS, k=k, n=n)
        tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
        assert tiles is not None
        recipe, bm, n_tiles = tiles
        expected_n_tiles = (n + 63) // 64
        assert bm == 1
        assert n_tiles == expected_n_tiles
        assert recipe == TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary")

    lm_source = _distributed(DType.BFLOAT16, (1, 2048))
    lm_weight = _distributed(VectorType(DType.BFLOAT16, (8, 2, 8)), (128, 31040))
    lm_result = _distributed(DType.FLOAT32, (1, 248320))
    assert dense.corex_packed_projection_tiles(lm_source, lm_weight, lm_result, 64) == (
        TaskLaunchRecipe(3880, 1, "ordinary"), 1, 3880,
    )
    lm_dynamic_source = _distributed(DType.BFLOAT16, (TOKENS, 2048))
    lm_dynamic_result = _distributed(DType.FLOAT32, (TOKENS, 248320))
    assert dense.corex_packed_projection_tiles(lm_dynamic_source, lm_weight, lm_dynamic_result, 64) is None


@pytest.mark.parametrize("k,n", BM2_SHAPES)
def test_corex_prefill_gemv_bm_tunable_constant_and_negative_validation(monkeypatch, k, n):
    expected_n_tiles = n // 64
    source, weight, result = _qkvz_types(TOKENS, k=k, n=n)

    monkeypatch.setattr(corex_dense, "_COREX_PREFILL_GEMV_BM", 1)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
        TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles,
    )

    monkeypatch.setattr(corex_dense, "_COREX_PREFILL_GEMV_BM", 4)
    recipe, bm, n_tiles = dense.corex_packed_projection_tiles(source, weight, result, 64)
    assert (bm, n_tiles) == (4, expected_n_tiles)
    assert recipe == TaskLaunchRecipe(ceil_div(TOKENS, 4) * expected_n_tiles, 1, "ordinary")
    assert recipe.grid_upper_bound == (512 * expected_n_tiles, 1, 1)

    monkeypatch.setattr(corex_dense, "_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC", False)
    if (k, n) in dense._COREX_BF16_DOT_SHAPES:
        assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
            TaskLaunchRecipe(ceil_div(TOKENS, 32) * expected_n_tiles, 1, "ordinary"), 32, expected_n_tiles,
        )
    else:
        assert dense.corex_packed_projection_tiles(source, weight, result, 64) == (
            TaskLaunchRecipe(TOKENS * expected_n_tiles, 1, "ordinary"), 1, expected_n_tiles,
        )

    monkeypatch.setattr(corex_dense, "_COREX_PREFILL_ROW_GEMV_DIAGNOSTIC", True)
    for bad_bm in (0, -2, True, "2"):
        monkeypatch.setattr(corex_dense, "_COREX_PREFILL_GEMV_BM", bad_bm)
        with pytest.raises(CodegenError, match="positive integer"):
            dense.corex_packed_projection_tiles(source, weight, result, 64)


def test_corex_packed_projection_tiles_negative_contracts():
    multi_cta = Placement((4, 4), "yx", "bb")
    source, weight, result = _qkvz_types(TOKENS, placement=multi_cta)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    other_var = DimVar("seq", 2, 2048)
    source, weight, result = _qkvz_types(other_var)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    too_wide = DimVar("tokens", 2, 4096)
    source, weight, result = _qkvz_types(too_wide)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    source, weight, result = _qkvz_types(TOKENS, k=2048, n=4096)
    assert dense.corex_packed_projection_tiles(source, weight, result, 64) is None

    bad_source = _distributed(DType.FLOAT16, (TOKENS, 2048))
    _, weight, result = _qkvz_types(TOKENS)
    assert dense.corex_packed_projection_tiles(bad_source, weight, result, 64) is None
