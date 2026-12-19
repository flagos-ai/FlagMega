# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unpack native Q6_K and multiply with BF16 Tensor Core operands."""

import triton
import triton.language as tl


@triton.jit
def _q6_k_decode_tile(weight, row, active, block, K: tl.constexpr, N: tl.constexpr, BK: tl.constexpr):
    # Each 64-code quarter has two contiguous low-nibble lanes and one
    # shared high-bit lane. Expand each lane only after loading all its bytes.
    quarter = block * (BK // 64) + tl.arange(0, BK // 64)
    base = weight + row[:, None] * (K // 256 * 210) + (quarter[None, :] // 4) * 210
    lane = tl.arange(0, 32)
    half = quarter // 2 % 2
    nibble = quarter % 2 * 4
    low0 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + lane[None, None, :],
                   active[:, None, None], 0)
    low1 = tl.load(base[:, :, None] + (half * 64)[None, :, None] + 32 + lane[None, None, :],
                   active[:, None, None], 0)
    hi = tl.load(base[:, :, None] + 128 + (half * 32)[None, :, None] + lane[None, None, :],
                 active[:, None, None], 0)
    hi = hi >> nibble[None, :, None]
    q0 = ((low0 >> nibble[None, :, None]) & 15) | ((hi & 3) << 4)
    q1 = ((low1 >> nibble[None, :, None]) & 15) | ((hi & 12) << 2)
    codes = tl.join(q0, q1).permute(0, 1, 3, 2).reshape(N, BK // 64, 4, 16)
    scale = tl.load(base[:, :, None] + 192 + ((quarter % 4) * 4)[None, :, None]
                    + tl.arange(0, 4)[None, None, :], active[:, None, None], 0).to(tl.int8)
    # The weight buffer is byte-addressable, including external weight views.
    d_low = tl.load(base + 208, active[:, None], 0).to(tl.uint16)
    d_high = tl.load(base + 209, active[:, None], 0).to(tl.uint16)
    d = (d_low | (d_high << 8)).to(tl.float16, bitcast=True)
    mult = scale.to(tl.float32) * d[:, :, None].to(tl.float32)
    decoded = (codes.to(tl.int32) - 32).to(tl.float32) * mult[:, :, :, None]
    return decoded.reshape(N, BK).to(tl.bfloat16)


@triton.jit
def q6_k_unpack(value, weight, dense_value, dense_weight, tokens,
                N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
                ROWS: tl.constexpr = 8, CAST_BLOCK: tl.constexpr = 1024):
    task = tl.program_id(0)
    weight_rows: tl.constexpr = N * (2 if PAIRED else 1)
    weight_tasks: tl.constexpr = triton.cdiv(weight_rows, ROWS) * (K // 256)
    if task < weight_tasks:
        block = task % (K // 256)
        row = task // (K // 256) * ROWS + tl.arange(0, ROWS)
        # Publish paired gate/up columns next to each other for the epilogue.
        source = row // 2 + (row % 2) * N if PAIRED else row
        w = _q6_k_decode_tile(weight, source, row < weight_rows, block, K, ROWS, 256)
        k = block * 256 + tl.arange(0, 256)
        tl.store(dense_weight + row[:, None] * K + k[None, :], w, row[:, None] < weight_rows)
    else:
        i = (task - weight_tasks) * CAST_BLOCK + tl.arange(0, CAST_BLOCK)
        x = tl.load(value + i, i < tokens * K, 0)
        tl.store(dense_value + i, x.to(tl.bfloat16), i < tokens * K)


@triton.jit
def q6_k_mma(
    value, weight, output, tokens, task,
    N: tl.constexpr, K: tl.constexpr, PAIRED: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    STAGES: tl.constexpr, GROUP_M: tl.constexpr,
):
    tl.static_assert(BLOCK_K % 64 == 0 and K % BLOCK_K == 0)
    outputs_per_tile: tl.constexpr = BLOCK_N // (2 if PAIRED else 1)
    tiles_n: tl.constexpr = triton.cdiv(N, outputs_per_tile)
    tiles_m = tl.cdiv(tokens, BLOCK_M)
    group = task // (GROUP_M * tiles_n)
    first_m = group * GROUP_M
    group_m = tl.minimum(tiles_m - first_m, GROUP_M)
    in_group = task % (GROUP_M * tiles_n)
    tile_m = first_m + in_group % group_m
    tile_n = in_group // group_m
    m = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
    column = tl.arange(0, BLOCK_N)
    n = tile_n * outputs_per_tile + column // (2 if PAIRED else 1)
    row = tile_n * BLOCK_N + column
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in tl.range(K // BLOCK_K, num_stages=STAGES):
        k = block * BLOCK_K + tl.arange(0, BLOCK_K)
        x = tl.load(value + m[:, None] * K + k[None, :], m[:, None] < tokens, 0)
        w = tl.trans(tl.load(weight + row[:, None] * K + k[None, :], n[:, None] < N, 0))
        acc = tl.dot(x, w, acc)
    if PAIRED:
        gate, up = tl.split(acc.reshape(BLOCK_M, outputs_per_tile, 2))
        acc = (gate * tl.sigmoid(gate)) * up
    out_n = tile_n * outputs_per_tile + tl.arange(0, outputs_per_tile)
    tl.store(output + m[:, None] * N + out_n[None, :], acc,
             (m[:, None] < tokens) & (out_n[None, :] < N))
