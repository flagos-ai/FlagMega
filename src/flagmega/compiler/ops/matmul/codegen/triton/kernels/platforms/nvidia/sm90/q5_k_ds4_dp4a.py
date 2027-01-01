# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper Q5_K projection with exact DS4 quantization and packed integer dots."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.q5_k.streamed_dot import (
    _flagmega_q5_k_dp4a_v4_tile,
)


@triton.jit
def q5_k_ds4_dp4a(
    source, weight, output, tokens,
    WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, WARPS: tl.constexpr,
    SOURCE_ROW_STRIDE: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr, OUTPUT_ROW_STRIDE: tl.constexpr,
    ALIGNED: tl.constexpr, VECTOR_SOURCE: tl.constexpr, SCHEDULE: tl.constexpr,
    DIRECT_SINGLETON: tl.constexpr = False,
):
    tl.static_assert(WIDTH % TILE_N == 0)
    tl.static_assert(SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc")
    cache: tl.constexpr = ".nc" if SCHEDULE == "pipelined_nc" else ".cs"
    prefetch: tl.constexpr = "register" if SCHEDULE == "pipelined_nc" else "l1"
    tiles: tl.constexpr = WIDTH // TILE_N
    base = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    if DIRECT_SINGLETON:
        row = base * TILE_N
        _flagmega_q5_k_dp4a_v4_tile(
            source, weight, output, row.to(tl.int64) * WEIGHT_ROW_STRIDE, row, True,
            K, TILE_N, WARPS, ALIGNED, VECTOR_SOURCE, cache, True, prefetch, True,
            EXACT_DIV=True, WEIGHT_ROW_STRIDE=WEIGHT_ROW_STRIDE,
        )
    else:
        stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
        for task in tl.range(base, tokens * tiles, stride):
            token = task // tiles
            row = task % tiles * TILE_N
            _flagmega_q5_k_dp4a_v4_tile(
                source + token.to(tl.int64) * SOURCE_ROW_STRIDE,
                weight,
                output + token.to(tl.int64) * OUTPUT_ROW_STRIDE,
                row.to(tl.int64) * WEIGHT_ROW_STRIDE,
                row,
                True,
                K, TILE_N, WARPS, ALIGNED, VECTOR_SOURCE, cache, True, prefetch, True,
                EXACT_DIV=True, WEIGHT_ROW_STRIDE=WEIGHT_ROW_STRIDE,
            )
