# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernel for row-wise gather."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def gather_rows_kernel(
    source_ptr,
    indices_ptr,
    result_ptr,
    rows,
    tokens,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    # Stride the row range so the kernel also covers every row when it runs
    # inside a fixed tile-grid program as a device function.
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        index = tl.load(indices_ptr + row)
        valid = (index >= 0) & (index < tokens)
        tl.device_assert(valid, "gather index outside active input")
        for begin in tl.range(0, WIDTH, TILE):
            column = begin + tl.arange(0, TILE)
            value = tl.load(
                source_ptr + index.to(tl.int64) * WIDTH + column,
                valid & (column < WIDTH),
                other=0,
            )
            tl.store(result_ptr + row * WIDTH + column, value, column < WIDTH)


__all__ = ["gather_rows_kernel"]
