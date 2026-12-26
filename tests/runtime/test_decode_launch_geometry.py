# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 3-bucket host staging, cold-expert auto-promotion, and DP4A 3+3+2 head planes."""

from __future__ import annotations

from types import SimpleNamespace


from flagmega.ir import DType, tensor_type


def test_sm120_int8_gemv_geometry_and_q6k_row4_contract():
    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection_geometry import int8_gemv_task_geometry
    from flagmega.codegen.triton.catalogs.quantized.block_fp8 import Q6_K_DP4A_Q8, Q6_K_DP4A_Q8_ROW4

    # Block-32 hc8 down projection (260x8192) uses 1-row tasks (grid=260, warps=4);
    # block-128 keeps 4-row tasks (grid=65, warps=4).
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=32) == (260, 4)
    assert int8_gemv_task_geometry(1, 256, 8192, reuse_rows=True, block_k=32) == (256, 4)
    assert int8_gemv_task_geometry(1, 260, 8192, reuse_rows=True, block_k=128) == (65, 4)
    assert Q6_K_DP4A_Q8.parameters["tile_n"] == 8
    assert Q6_K_DP4A_Q8_ROW4.parameters["tile_n"] == 4


def test_sm120_router_logits_four_row_threshold():
    from flagmega.codegen.triton.implementation import _plan_fp32_router_logits

    def make_req(experts):
        act = tensor_type(DType.FLOAT32, (1, 2048))
        weights = tensor_type(DType.BFLOAT16, (experts, 2048))
        result = tensor_type(DType.FLOAT32, (1, experts))
        return SimpleNamespace(
            result_type=result,
            input_types=(act, weights),
            params={"tile_k": 256, "num_warps": 4},
        )

    # in_proj_ba (64x2048) uses 1 row/CTA (grid=64) instead of 4 rows/CTA (grid=16);
    # MoE router (256x2048) uses 4 rows/CTA (grid=64).
    assert _plan_fp32_router_logits(None, make_req(64)) == ((64, 4), "router_logits")
    assert _plan_fp32_router_logits(None, make_req(256)) == ((64, 4), "router_logits")
