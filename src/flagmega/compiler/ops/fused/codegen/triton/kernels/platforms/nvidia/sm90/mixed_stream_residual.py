# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Combine a scalar-gated branch and inject it into dense residual streams."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def mixed_stream_residual(
    residual, first, second, gate, injection, result, rows,
    FULL: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, TILE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr, GATE_SIGMOID: tl.constexpr,
):
    for task in tl.range(tl.program_id(0), rows * TILES_PER_ROW, tl.num_programs(0)):
        row = task // TILES_PER_ROW
        col = (task % TILES_PER_ROW) * TILE + tl.arange(0, TILE)
        valid = col < FULL
        offset = row * FULL + col
        branch_offset = row * HIDDEN + col % HIDDEN
        stream = col // HIDDEN
        original = tl.load(residual + offset, valid, other=0.0)
        branch_a = tl.load(first + branch_offset, valid, other=0.0)
        branch_b = tl.load(second + branch_offset, valid, other=0.0)
        alpha = tl.load(gate + row)
        if GATE_SIGMOID:
            alpha = tl.sigmoid(alpha)
        delta = branch_a + libdevice.mul_rn(branch_b, alpha)
        beta = tl.load(injection + row * STREAMS + stream, valid, other=0.0)
        tl.store(result + offset, original + libdevice.mul_rn(delta, beta), valid)
