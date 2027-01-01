# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One SM90 task per residual stream and normalization row."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def injected_stream_rms(
    residual, branch, gate, weight, updated, normalized, rows,
    STREAMS: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr, EPSILON: tl.constexpr, WEIGHT_BIAS: tl.constexpr,
    GATE_STRIDE: tl.constexpr, GATE_OFFSET: tl.constexpr, HAS_GATE_SCALE: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
):
    col = tl.arange(0, TILE)
    valid = col < WIDTH
    for task in tl.range(tl.program_id(0), rows * STREAMS, tl.num_programs(0)):
        row = task // STREAMS
        stream = task % STREAMS
        offset = task * WIDTH + col
        residual_value = tl.load(residual + offset, valid, other=0.0)
        branch_value = tl.load(branch + row * WIDTH + col, valid, other=0.0)
        gate_value = tl.load(gate + row * GATE_STRIDE + GATE_OFFSET + stream)
        if HAS_GATE_SCALE:
            gate_value = tl.sigmoid(gate_value * GATE_IN_SCALE) * GATE_OUT_SCALE
        new_residual = residual_value + libdevice.fmul_rn(branch_value, gate_value)
        squared = tl.where(valid, new_residual * new_residual, 0.0)
        inverse_rms = tl.rsqrt(tl.sum(squared, axis=0) / WIDTH + EPSILON)
        scale = tl.load(weight + stream * WIDTH + col, valid, other=0.0) + WEIGHT_BIAS
        tl.store(updated + offset, new_residual, valid)
        tl.store(normalized + offset, (new_residual * inverse_rms) * scale, valid)
