# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused sigmoid, weighted stream reduction and scaling."""

import triton
import triton.language as tl


@triton.jit
def hc_stream_collapse(
    source, gate, result, rows,
    STREAMS: tl.constexpr, STREAM_TILE: tl.constexpr,
    WIDTH: tl.constexpr, TILE: tl.constexpr, TILES_PER_ROW: tl.constexpr, STREAM_SCALE: tl.constexpr,
):
    stream = tl.arange(0, STREAM_TILE)
    for task in tl.range(tl.program_id(0), rows * TILES_PER_ROW, tl.num_programs(0)):
        row = task // TILES_PER_ROW
        column = (task % TILES_PER_ROW) * TILE + tl.arange(0, TILE)
        offset = (row * STREAMS + stream[:, None]) * WIDTH + column[None, :]
        valid = (stream[:, None] < STREAMS) & (column[None, :] < WIDTH)
        value = tl.load(source + offset, valid, other=0.0)
        score = tl.load(gate + offset, valid, other=0.0)
        mixed = tl.sum(value * tl.sigmoid(score), axis=0) * STREAM_SCALE
        tl.store(result + row * WIDTH + column, mixed, column < WIDTH)
