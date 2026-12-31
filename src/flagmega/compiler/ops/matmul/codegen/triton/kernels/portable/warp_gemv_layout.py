# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TLE layout-annotated warp GEMV Triton kernel."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def warp_gemv_layout_kernel(
    source_ptr,
    weight_ptr,
    result_ptr,
    K: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PRODUCT_DTYPE: tl.constexpr,
):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [4, 1], [1, 0])
    rows_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    cols_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    row = tl.program_id(0) * TILE_N + tle.gpu.set_layout(tl.arange(0, TILE_N), rows_layout)
    col = tle.gpu.set_layout(tl.arange(0, BLOCK_K), cols_layout)
    x = tl.load(source_ptr + col, mask=col < K, other=0).to(tl.float32)
    w = tl.load(weight_ptr + row[:, None] * K + col[None, :], mask=col[None, :] < K, other=0).to(tl.float32)
    products = (x[None, :] * w).to(PRODUCT_DTYPE).to(tl.float32)
    products = tle.gpu.set_layout(products, layout)
    tl.store(result_ptr + row, tl.sum(products, 1))


__all__ = ["warp_gemv_layout_kernel"]
