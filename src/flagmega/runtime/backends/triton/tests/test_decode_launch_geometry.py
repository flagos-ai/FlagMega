# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for 3-bucket host staging, cold-expert auto-promotion, and DP4A 3+3+2 head planes."""

from __future__ import annotations

from types import SimpleNamespace


from flagmega.ir import DType, tensor_type


def test_sm120_router_logits_four_row_threshold():
    from flagmega.compiler.core.codegen.triton.implementation import _plan_fp32_router_logits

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
