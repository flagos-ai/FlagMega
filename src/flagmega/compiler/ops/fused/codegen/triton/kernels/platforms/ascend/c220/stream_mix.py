# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend C220 tiled residual stream injection, normalization, and mixing kernels."""

import triton
import triton.language as tl


@triton.jit
def c220_injected_stream_rms(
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
        new_residual = residual_value + branch_value * gate_value
        squared = tl.where(valid, new_residual * new_residual, 0.0)
        inverse_rms = tl.rsqrt(tl.sum(squared, axis=0) / WIDTH + EPSILON)
        scale = tl.load(weight + stream * WIDTH + col, valid, other=0.0) + WEIGHT_BIAS
        tl.store(updated + offset, new_residual, valid)
        tl.store(normalized + offset, (new_residual * inverse_rms) * scale, valid)


@triton.jit
def c220_mixed_stream_residual(
    residual, first, second, gate, injection, result, rows,
    FULL: tl.constexpr, HIDDEN: tl.constexpr, STREAMS: tl.constexpr, TILE: tl.constexpr,
    TILES_PER_ROW: tl.constexpr, GATE_SIGMOID: tl.constexpr,
):
    for task in tl.range(tl.program_id(0), rows * TILES_PER_ROW, tl.num_programs(0)):
        row = task // TILES_PER_ROW
        tile_idx = task % TILES_PER_ROW
        col = tile_idx * TILE + tl.arange(0, TILE)
        valid = col < FULL
        offset = row * FULL + col
        if HIDDEN % TILE == 0:
            tiles_per_stream: tl.constexpr = HIDDEN // TILE
            stream = tile_idx // tiles_per_stream
            branch_offset = row * HIDDEN + (tile_idx % tiles_per_stream) * TILE + tl.arange(0, TILE)
            beta = tl.load(injection + row * STREAMS + stream)
        else:
            branch_offset = row * HIDDEN + col % HIDDEN
            stream = col // HIDDEN
            beta = tl.load(injection + row * STREAMS + stream, valid, other=0.0)
        original = tl.load(residual + offset, valid, other=0.0)
        branch_a = tl.load(first + branch_offset, valid, other=0.0)
        branch_b = tl.load(second + branch_offset, valid, other=0.0)
        alpha = tl.load(gate + row)
        if GATE_SIGMOID:
            alpha = tl.sigmoid(alpha)
        delta = branch_a + branch_b * alpha
        tl.store(result + offset, original + delta * beta, valid)
