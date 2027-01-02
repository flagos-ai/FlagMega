# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tiled 2D transpose over Ascend vector cores."""

import triton
import triton.language as tl


@triton.jit
def transpose_2d_kernel(
    source, result,
    SRC_ROWS: tl.constexpr, SRC_COLS: tl.constexpr,
    TILE_LARGE: tl.constexpr, SMALL_PAD: tl.constexpr,
    ROW_IS_SMALL: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    if ROW_IS_SMALL:
        r = tl.arange(0, SMALL_PAD)
        c_lane = tl.arange(0, TILE_LARGE)
        for c_start in tl.range(pid * TILE_LARGE, SRC_COLS, step * TILE_LARGE):
            c = c_start + c_lane
            load_mask = (r[:, None] < SRC_ROWS) & (c[None, :] < SRC_COLS)
            block = tl.load(source + r[:, None] * SRC_COLS + c[None, :], mask=load_mask, other=0)
            store_mask = (c[:, None] < SRC_COLS) & (r[None, :] < SRC_ROWS)
            tl.store(result + c[:, None] * SRC_ROWS + r[None, :], tl.trans(block), mask=store_mask)
    else:
        r_lane = tl.arange(0, TILE_LARGE)
        c = tl.arange(0, SMALL_PAD)
        for r_start in tl.range(pid * TILE_LARGE, SRC_ROWS, step * TILE_LARGE):
            r = r_start + r_lane
            load_mask = (r[:, None] < SRC_ROWS) & (c[None, :] < SRC_COLS)
            block = tl.load(source + r[:, None] * SRC_COLS + c[None, :], mask=load_mask, other=0)
            store_mask = (c[:, None] < SRC_COLS) & (r[None, :] < SRC_ROWS)
            tl.store(result + c[:, None] * SRC_ROWS + r[None, :], tl.trans(block), mask=store_mask)
