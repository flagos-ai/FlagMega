# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed Q4_0 decode projections over prepared FP32 activations."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import decode_small_block_k_tile
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def _slice_q4_activation(table, start, BLOCKS: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (start, 0), (BLOCKS, 8), (1, 1))
    indices = tl.broadcast_to((start + tl.arange(0, BLOCKS))[:, None], (BLOCKS, 8))
    return tl.gather(table, indices, 0)


@triton.jit
def load_q4_burst_activation(source, K: tl.constexpr):
    blocks: tl.constexpr = K // 32
    padded_blocks: tl.constexpr = triton.next_power_of_2(blocks)
    block = tl.arange(0, padded_blocks)
    lane = tl.arange(0, 8)
    offsets = block[:, None] * 32 + lane[None, :] * 2
    if blocks == padded_blocks:
        return (
            tl.load(source + offsets).to(tl.float32),
            tl.load(source + offsets + 1).to(tl.float32),
            tl.load(source + offsets + 16).to(tl.float32),
            tl.load(source + offsets + 17).to(tl.float32),
        )
    active = block[:, None] < blocks
    return (
        tl.load(source + offsets, active, 0.0).to(tl.float32),
        tl.load(source + offsets + 1, active, 0.0).to(tl.float32),
        tl.load(source + offsets + 16, active, 0.0).to(tl.float32),
        tl.load(source + offsets + 17, active, 0.0).to(tl.float32),
    )


@triton.jit
def burst_q4_0_dot(x0, x1, x2, x3, weight, row_offsets, row_mask, K: tl.constexpr, BLOCKS: tl.constexpr):
    """Dot a hoisted activation against contiguous FP16 bursts of Q4_0 rows."""
    TILE_N: tl.constexpr = row_offsets.shape[0]
    WORDS: tl.constexpr = 9
    BURST_WORDS: tl.constexpr = triton.next_power_of_2(BLOCKS * WORDS)
    word_lane = tl.arange(0, BURST_WORDS)
    block_lane = tl.arange(0, BLOCKS)
    packed_lane = tl.arange(0, BLOCKS * 8)
    scale_index = tl.broadcast_to((block_lane * WORDS)[None, :], (TILE_N, BLOCKS))
    code_index = (packed_lane >> 3) * WORDS + 1 + (packed_lane & 7)
    code_index = tl.broadcast_to(code_index[None, :], (TILE_N, BLOCKS * 8))
    weight_f16 = weight.to(tl.pointer_type(tl.float16))
    acc = tl.zeros((TILE_N, BLOCKS), tl.float32)
    for start in tl.range(0, K // 32, BLOCKS):
        words = tl.load(
            weight_f16 + (row_offsets[:, None] >> 1) + start * WORDS + word_lane[None, :],
            row_mask[:, None] & (word_lane[None, :] < BLOCKS * WORDS),
            other=0.0,
        )
        scales = tl.gather(words, scale_index, 1).to(tl.float32)
        codes = tl.reshape(tl.gather(words, code_index, 1), (TILE_N, BLOCKS, 8)).to(tl.int16, bitcast=True)
        if K == BLOCKS * 32:
            even_x = x0
            odd_x = x1
            even_x_high = x2
            odd_x_high = x3
        else:
            even_x = _slice_q4_activation(x0, start, BLOCKS)
            odd_x = _slice_q4_activation(x1, start, BLOCKS)
            even_x_high = _slice_q4_activation(x2, start, BLOCKS)
            odd_x_high = _slice_q4_activation(x3, start, BLOCKS)
        products = ((codes & 15) - 8).to(tl.float32) * even_x[None, :, :]
        products += (((codes >> 8) & 15) - 8).to(tl.float32) * odd_x[None, :, :]
        products += (((codes >> 4) & 15) - 8).to(tl.float32) * even_x_high[None, :, :]
        products += (((codes >> 12) & 15) - 8).to(tl.float32) * odd_x_high[None, :, :]
        acc += scales * tl.sum(products, 2)
    return tl.sum(acc, 1)


@triton.jit
def q4_prepared_projection(prepared, weight, destination, row_start, ROW_STEP: tl.constexpr,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr):
    row_bytes: tl.constexpr = K // 32 * 18
    if K % 256 == 0:
        BLOCKS: tl.constexpr = (
            32 if (K % 1024 == 0 and (TILE_N <= 8 or K <= 4096))
            else (16 if K % 512 == 0 else 8)
        )
        x0, x1, x2, x3 = load_q4_burst_activation(prepared, K)
        for start in tl.range(row_start * TILE_N, N, ROW_STEP * TILE_N):
            rows = start + tl.arange(0, TILE_N)
            row_mask = rows < N
            row_offsets = rows.to(tl.int64) * row_bytes if N * row_bytes > 2**31 else rows * row_bytes
            result = burst_q4_0_dot(x0, x1, x2, x3, weight, row_offsets, row_mask, K, BLOCKS)
            tl.store(destination + rows, result, row_mask)
        return
    lanes = tl.arange(0, 32)
    for start in tl.range(row_start * TILE_N, N, ROW_STEP * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        row_mask = rows < N
        row_offsets = rows * row_bytes
        accumulator = tl.zeros((TILE_N, 32), tl.float32)
        for k in tl.range(0, K, 32):
            activation = tl.load(prepared + k + lanes)
            decoded = decode_small_block_k_tile(weight, row_offsets, k, row_mask, K, 32, True)
            accumulator += activation[None, :] * decoded
        tl.store(destination + rows, tl.sum(accumulator, axis=1), row_mask)
