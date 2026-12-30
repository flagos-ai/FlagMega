# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable tiled warp GEMV Triton kernel (no TLE dependency)."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def warp_gemv_tiled_kernel(
    source_ptr,
    weight_ptr,
    result_ptr,
    K: tl.constexpr,
    LOCAL_N_CAPACITY: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PRODUCT_DTYPE: tl.constexpr,
):
    EFF_BLOCK_K: tl.constexpr = BLOCK_K if TILE_N == 1 else (BLOCK_K if BLOCK_K < 512 else 512)
    for row_start in tl.range(tl.program_id(0) * TILE_N, LOCAL_N_CAPACITY, tl.num_programs(0) * TILE_N):
        row = row_start + tl.arange(0, TILE_N)
        acc = tl.full((TILE_N,), 0.0, tl.float32)
        for k_start in tl.range(0, K, EFF_BLOCK_K):
            col = k_start + tl.arange(0, EFF_BLOCK_K)
            x = tl.load(source_ptr + col, mask=col < K, other=0).to(tl.float32)
            w = tl.load(weight_ptr + row[:, None] * K + col[None, :], mask=col[None, :] < K, other=0).to(tl.float32)
            products = (x[None, :] * w).to(PRODUCT_DTYPE).to(tl.float32)
            acc += tl.sum(products, 1)
        tl.store(result_ptr + row, acc)


__all__ = ["warp_gemv_tiled_kernel"]
