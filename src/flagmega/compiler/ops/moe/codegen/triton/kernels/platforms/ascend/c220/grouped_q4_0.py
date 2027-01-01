# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Ascend c220 block-vectorized native GGUF Q4_0 grouped matmul kernel."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _q4_0_block_step(
    acc,
    x_base,
    expert_base,
    rows,
    start,
    K_BLOCKS: tl.constexpr,
    BLOCKS: tl.constexpr,
    USE_INT64_ROW: tl.constexpr,
):
    # Caller enforces K_BLOCKS % BLOCKS == 0 and WIDTH >= TILE_N (with scalar
    # back-shifted rows), so every weight/activation load is strictly affine,
    # in-bounds, and unmasked (avoiding Ascend BiShengHIR i8 masked-load bugs).
    blocks = start + tl.arange(0, BLOCKS)
    lanes = tl.arange(0, 16)
    x_off = blocks[:, None] * 32 + lanes[None, :]
    x_lo = tl.load(x_base + x_off).to(tl.float32)
    x_hi = tl.load(x_base + (x_off + 16)).to(tl.float32)

    row_idx = rows.to(tl.int64) if USE_INT64_ROW else rows
    blk_idx = blocks.to(tl.int64) if USE_INT64_ROW else blocks
    row_bytes: tl.constexpr = K_BLOCKS * 18
    byte_off = row_idx[:, None] * row_bytes + blk_idx[None, :] * 18
    payload_ptr = expert_base + (byte_off[:, :, None] + 2 + lanes[None, None, :])

    # FP16 scales are reconstructed from byte pairs in value space (no uint8* -> float16* cast).
    packed = tl.load(payload_ptr)
    s_lo = tl.load(expert_base + byte_off).to(tl.int16)
    s_hi = tl.load(expert_base + (byte_off + 1)).to(tl.int16)
    scale = (s_lo | (s_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)

    # Reduce low and high nibble halves sequentially to halve peak 3D FP32 UB footprint.
    p16 = packed.to(tl.int16)
    lo = ((p16 & 15) - 8).to(tl.float32)
    lo_dots = tl.sum(lo * x_lo[None, :, :], axis=2)
    hi = ((p16 >> 4) - 8).to(tl.float32)
    hi_dots = tl.sum(hi * x_hi[None, :, :], axis=2)
    return tl.fma(lo_dots + hi_dots, scale, acc)


@triton.jit
def grouped_q4_0_kernel(
    source_ptr,
    weight_ptr,
    indices_ptr,
    output_ptr,
    tokens,
    EXPERTS: tl.constexpr,
    ROUTES: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE_N: tl.constexpr,
    BLOCKS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SOURCE_IS_3D: tl.constexpr,
    SOURCE_TOK_STRIDE: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr,
    IDX_TOK_STRIDE: tl.constexpr,
    IDX_ROUTE_STRIDE: tl.constexpr,
    OUT_TOK_STRIDE: tl.constexpr,
    OUT_ROUTE_STRIDE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    K_BLOCKS: tl.constexpr = K // 32
    N_TILES: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    FULL_N: tl.constexpr = WIDTH % TILE_N == 0
    EXPERT_BYTES: tl.constexpr = WIDTH * K_BLOCKS * 18
    USE_INT64_ROW: tl.constexpr = EXPERT_BYTES >= 2147483648

    base_tid = tl.program_id(0) + tl.num_programs(0) * (
        tl.program_id(1) + tl.num_programs(1) * tl.program_id(2)
    )
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    total_tasks = tokens * (ROUTES * N_TILES)
    n_lane = tl.arange(0, TILE_N)
    zero_i64 = tl.full((), 0, tl.int64)

    for task in tl.range(base_tid, total_tasks, stride):
        token = task // (ROUTES * N_TILES)
        rem = task % (ROUTES * N_TILES)
        route = rem // N_TILES
        tile = rem % N_TILES
        tok64 = token.to(tl.int64)
        route64 = route.to(tl.int64)

        expert = tl.load(
            indices_ptr + tok64 * IDX_TOK_STRIDE + route64 * IDX_ROUTE_STRIDE
        ).to(tl.int64)
        valid_expert = (expert >= 0) & (expert < EXPERTS)
        tl.device_assert(valid_expert, "Grouped matmul expert index is outside the weight bank")
        safe_expert = tl.where(valid_expert, expert, zero_i64)

        expert_base = weight_ptr + safe_expert * EXPERT_BYTES
        if SOURCE_IS_3D:
            x_base = source_ptr + tok64 * SOURCE_TOK_STRIDE + route64 * SOURCE_ROUTE_STRIDE
        else:
            x_base = source_ptr + tok64 * SOURCE_TOK_STRIDE

        # Scalar back-shift keeps row indices strictly affine and in-bounds
        # (0 <= rows < WIDTH, guaranteed by WIDTH >= TILE_N).
        tile_start = tile * TILE_N
        row_start = tile_start if FULL_N else tl.minimum(tile_start, WIDTH - TILE_N)
        rows = row_start + n_lane
        acc = tl.zeros((TILE_N, BLOCKS), tl.float32)
        if K_BLOCKS <= BLOCKS:
            acc = _q4_0_block_step(
                acc, x_base, expert_base, rows, 0,
                K_BLOCKS, BLOCKS, USE_INT64_ROW,
            )
        else:
            for start in tl.range(0, K_BLOCKS, BLOCKS, num_stages=NUM_STAGES):
                acc = _q4_0_block_step(
                    acc, x_base, expert_base, rows, start,
                    K_BLOCKS, BLOCKS, USE_INT64_ROW,
                )

        valid_mask = (rows < WIDTH) & valid_expert
        result = tl.where(valid_mask, tl.sum(acc, axis=1), 0.0).to(OUT_DTYPE)
        out_base = output_ptr + tok64 * OUT_TOK_STRIDE + route64 * OUT_ROUTE_STRIDE
        if FULL_N:
            tl.store(out_base + rows, result)
        else:
            if tile_start + TILE_N <= WIDTH:
                tl.store(out_base + rows, result)
            else:
                tl.store(out_base + rows, result, mask=rows >= tile_start)


__all__ = ["grouped_q4_0_kernel"]
