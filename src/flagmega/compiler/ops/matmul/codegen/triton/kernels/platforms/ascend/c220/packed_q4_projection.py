# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed Q4_0 decode projections over prepared FP32 activations."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import decode_small_block_k_tile


@triton.jit
def q4_prepared_projection(prepared, weight, destination, row_start, ROW_STEP: tl.constexpr,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr):
    row_bytes: tl.constexpr = K // 32 * 18
    lanes = tl.arange(0, 32)
    for start in tl.range(row_start * TILE_N, N, ROW_STEP * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        row_mask = rows < N
        row_offsets = rows * row_bytes
        # The portable projection accumulates each of the 32 block lanes across K before reducing the row.
        accumulator = tl.zeros((TILE_N, 32), tl.float32)
        for k in tl.range(0, K, 32):
            activation = tl.load(prepared + k + lanes)
            decoded = decode_small_block_k_tile(weight, row_offsets, k, row_mask, K, 32, True)
            accumulator += activation[None, :] * decoded
        tl.store(destination + rows, tl.sum(accumulator, axis=1), row_mask)
