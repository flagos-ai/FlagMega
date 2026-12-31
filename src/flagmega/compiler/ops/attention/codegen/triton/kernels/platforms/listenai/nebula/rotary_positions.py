# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""ListenAI Nebula rotary position Triton kernel using host log2(theta) + tl.exp2."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def rotary_positions_exp2_kernel(
    positions_ptr,
    cos_ptr,
    sin_ptr,
    rows,
    table_ptr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    LOG2_THETA: tl.constexpr,
    SCALE: tl.constexpr,
    ACCURATE: tl.constexpr,
    HAS_TABLE: tl.constexpr,
    POSITIONS_IN_TABLE: tl.constexpr,
    FREQUENCIES: tl.constexpr,
):
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        column = tl.arange(0, TILE)
        position = tl.load(positions_ptr + row)
        if HAS_TABLE:
            valid = (position >= 0) & (position < POSITIONS_IN_TABLE)
            tl.device_assert(valid, "rotary position outside cache")
            offset = position.to(tl.int64) * (2 * WIDTH) + column
            cosine = tl.load(table_ptr + offset, (column < WIDTH) & valid, other=0)
            sine = tl.load(table_ptr + offset + WIDTH, (column < WIDTH) & valid, other=0)
        else:
            index = column % (WIDTH // 2)
            if len(FREQUENCIES) > 0:
                frequency = tl.full((TILE,), 0, tl.float32)
                for i in tl.static_range(len(FREQUENCIES)):
                    frequency = tl.where(index == i, FREQUENCIES[i], frequency)
            elif ACCURATE:
                frequency = 1.0 / tl.exp2(LOG2_THETA * (index.to(tl.float32) * (2.0 / WIDTH)))
            else:
                frequency = tl.exp2(LOG2_THETA * (index.to(tl.float32) * (-2.0 / WIDTH)))
            angle = position.to(tl.float32) * frequency
            cosine = tl.cos(angle) * SCALE
            sine = tl.sin(angle) * SCALE
        output = row * WIDTH + column
        tl.store(cos_ptr + output, cosine, column < WIDTH)
        tl.store(sin_ptr + output, sine, column < WIDTH)


__all__ = ["rotary_positions_exp2_kernel"]
