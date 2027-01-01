# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend C220 planar Q4_0 GEMV kernels with inlined FP8 activation preparation."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.fp8_roundtrip import fp8_roundtrip

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def _slice_planar_2d(table, start, COUNT: tl.constexpr, WIDTH: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (start, 0), (COUNT, WIDTH), (1, 1))
    indices = tl.broadcast_to((start + tl.arange(0, COUNT))[:, None], (COUNT, WIDTH))
    return tl.gather(table, indices, 0)


@triton.jit
def _slice_planar_1d(table, start, COUNT: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (start,), (COUNT,), (1,))
    return tl.gather(table, start + tl.arange(0, COUNT), 0)


@triton.jit
def _prep_fp8_pair(x_lo, x_hi):
    max_lo = tl.max(tl.abs(x_lo), axis=1)
    max_hi = tl.max(tl.abs(x_hi), axis=1)
    maximum = tl.maximum(max_lo, max_hi)[:, None]
    scale = tl.where(maximum > 0, maximum / 448.0, 1.0)
    x_lo = fp8_roundtrip(tl.clamp(x_lo / scale, -448.0, 448.0)) * scale
    x_hi = fp8_roundtrip(tl.clamp(x_hi / scale, -448.0, 448.0)) * scale
    return x_lo, x_hi


@triton.jit
def _load_planar_q4_activation(source, K: tl.constexpr, PREPARE_FP8: tl.constexpr = False):
    blocks: tl.constexpr = K // 32
    padded_blocks: tl.constexpr = triton.next_power_of_2(blocks)
    group = tl.arange(0, padded_blocks)
    lane = tl.arange(0, 16)
    offsets = group[:, None] * 32 + lane[None, :]
    if blocks == padded_blocks:
        x_lo = tl.load(source + offsets).to(tl.float32)
        x_hi = tl.load(source + offsets + 16).to(tl.float32)
    else:
        active = group[:, None] < blocks
        x_lo = tl.load(source + offsets, active, 0.0).to(tl.float32)
        x_hi = tl.load(source + offsets + 16, active, 0.0).to(tl.float32)
    if PREPARE_FP8:
        x_lo, x_hi = _prep_fp8_pair(x_lo, x_hi)
    x_hi_delta = x_hi - 16.0 * x_lo
    bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
    return x_lo, x_hi_delta, bias


@triton.jit
def _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, col_start,
                            K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                            TILE_K: tl.constexpr, WIDTH: tl.constexpr):
    blocks: tl.constexpr = K // 32
    groups: tl.constexpr = TILE_K // 32
    if N * (blocks * 18) > 2**31:
        tile = tile.to(tl.int64)
    block_base = tile * blocks
    scales = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    cols = col_start + tl.arange(0, WIDTH)
    if groups == 1:
        acc = tl.zeros((WIDTH,), tl.float32)
        for group in tl.range(0, blocks):
            code_ptr = tl.make_block_ptr(
                weight + block_base * (16 * TILE_N), (K // 2, TILE_N), (TILE_N, 1),
                (group * 16, col_start), (16, WIDTH), (1, 0),
            )
            packed = tl.load(code_ptr)
            scale = tl.load(scales + (block_base + group) * TILE_N + cols)
            lo = _slice_planar_2d(x_lo, group, 1, 16).reshape((16, 1))
            hi = _slice_planar_2d(x_hi_delta, group, 1, 16).reshape((16, 1))
            correction = _slice_planar_1d(bias, group, 1)
            high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
            products = tl.fma(packed.to(tl.float32), lo, high_code * hi)
            acc = tl.fma(tl.sum(products, axis=0) + correction, scale.to(tl.float32), acc)
        return acc
    acc = tl.zeros((groups, WIDTH), tl.float32)
    for group in tl.range(0, blocks, groups):
        block = block_base + group
        packed = tl.load(weight + block * (16 * TILE_N)
                         + tl.arange(0, groups * 16)[:, None] * TILE_N + cols[None, :])
        scale = tl.load(scales + block * TILE_N
                        + tl.arange(0, groups)[:, None] * TILE_N + cols[None, :])
        high_code = (packed.to(tl.int16) >> 4).reshape((groups, 16, WIDTH))
        packed = packed.reshape((groups, 16, WIDTH))
        lo = _slice_planar_2d(x_lo, group, groups, 16)
        hi = _slice_planar_2d(x_hi_delta, group, groups, 16)
        correction = _slice_planar_1d(bias, group, groups)
        products = tl.fma(packed.to(tl.float32), lo[:, :, None],
                          high_code.to(tl.float32) * hi[:, :, None])
        acc = tl.fma(tl.sum(products, axis=1) + correction[:, None], scale.to(tl.float32), acc)
    return tl.sum(acc, axis=0)


@triton.jit
def tiled_planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                           TILE_K: tl.constexpr, TAIL_N: tl.constexpr = 0,
                           PREPARE_FP8: tl.constexpr = False):
    x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8)
    tiles: tl.constexpr = N // TILE_N
    full_tiles = tiles // row_step * row_step if TAIL_N else tiles
    cols = tl.arange(0, TILE_N)
    for tile in tl.range(row_start, full_tiles, row_step):
        if N > 2**31:
            tile = tile.to(tl.int64)
        logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, 0,
                                         K, N, TILE_N, TILE_K, TILE_N)
        tl.store(destination + tile * TILE_N + cols, logits)
    if TAIL_N:
        slices: tl.constexpr = TILE_N // TAIL_N
        tail_tasks = (tiles - full_tiles) * slices
        for task in tl.range(row_start, tail_tasks, row_step):
            tile = full_tiles + task // slices
            col_start = (task % slices) * TAIL_N
            if N > 2**31:
                tile = tile.to(tl.int64)
            logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, col_start,
                                             K, N, TILE_N, TILE_K, TAIL_N)
            tl.store(destination + tile * TILE_N + col_start + tl.arange(0, TAIL_N), logits)


@triton.jit
def matrix_planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                            K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                            TILE_K: tl.constexpr, PREPARE_FP8: tl.constexpr = False):
    """Persistent vector GEMV over matrix-planar Q4_0 weights."""
    groups: tl.constexpr = TILE_K // 32
    k_blocks: tl.constexpr = K // 32
    code_stride: tl.constexpr = K // 2
    HOIST_X: tl.constexpr = K <= 2048
    if HOIST_X:
        x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8)
    scales = (weight + N * code_stride).to(tl.pointer_type(tl.float16))
    code_lanes = tl.arange(0, groups * 16)
    group_lanes = tl.arange(0, groups)
    lane16 = tl.arange(0, 16)
    for start in tl.range(row_start * TILE_N, N, row_step * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        row_mask = rows < N
        row_i = rows.to(tl.int64) if N * code_stride > 2**31 else rows
        acc = tl.zeros((TILE_N, groups), tl.float32)
        for k_block in tl.range(0, k_blocks, groups):
            if HOIST_X:
                lo = _slice_planar_2d(x_lo, k_block, groups, 16)
                hi = _slice_planar_2d(x_hi_delta, k_block, groups, 16)
                correction = _slice_planar_1d(bias, k_block, groups)
            else:
                x_off = (k_block + group_lanes[:, None]) * 32 + lane16[None, :]
                t_lo = tl.load(source + x_off).to(tl.float32)
                t_hi = tl.load(source + x_off + 16).to(tl.float32)
                if PREPARE_FP8:
                    t_lo, t_hi = _prep_fp8_pair(t_lo, t_hi)
                lo = t_lo
                hi = t_hi - 16.0 * t_lo
                correction = -8.0 * tl.sum(t_lo + t_hi, axis=1)
            code_ptr = weight + row_i[:, None] * code_stride + k_block * 16 + code_lanes[None, :]
            scale_ptr = scales + row_i[:, None] * k_blocks + k_block + group_lanes[None, :]
            if N % TILE_N:
                codes = tl.load(code_ptr, row_mask[:, None], other=0)
                scale = tl.load(scale_ptr, row_mask[:, None], other=0.0).to(tl.float32)
            else:
                codes = tl.load(code_ptr)
                scale = tl.load(scale_ptr).to(tl.float32)
            packed = codes.reshape((TILE_N, groups, 16))
            high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
            products = tl.fma(packed.to(tl.float32), lo[None, :, :], high_code * hi[None, :, :])
            acc = tl.fma(tl.sum(products, axis=2) + correction[None, :], scale, acc)
        tl.store(destination + rows, tl.sum(acc, axis=1), mask=row_mask if N % TILE_N else None)
