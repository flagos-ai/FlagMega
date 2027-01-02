# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend C220 planar Q4_0 GEMV kernels with 1-wave FP8 prep and FP16-code paths."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.fp8_roundtrip import fp8_roundtrip

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def prepare_q4_fp8_strided(source, prepared, K: tl.constexpr):
    lane = tl.arange(0, 32)
    for group in tl.range(tl.program_id(0), K // 32, tl.num_programs(0)):
        offset = group * 32 + lane
        value = tl.load(source + offset).to(tl.float32)
        maximum = tl.max(tl.abs(value), 0)
        scale = tl.where(maximum > 0, maximum * 0.002232142857142857, 1.0)
        inv_scale = tl.where(maximum > 0, 448.0 / maximum, 1.0)
        units = tl.clamp(value * inv_scale, -448.0, 448.0)
        tl.store(prepared + offset, fp8_roundtrip(units) * scale)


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
def _prep_fp8_block(x):
    maximum = tl.max(tl.abs(x), axis=1)[:, None]
    scale = tl.where(maximum > 0, maximum * 0.002232142857142857, 1.0)
    inv_scale = tl.where(maximum > 0, 448.0 / maximum, 1.0)
    return fp8_roundtrip(tl.clamp(x * inv_scale, -448.0, 448.0)) * scale


@triton.jit
def _load_planar_q4_activation(source, K: tl.constexpr, PREPARE_FP8: tl.constexpr = False,
                               FP16_CODES: tl.constexpr = False):
    blocks: tl.constexpr = K // 32
    padded_blocks: tl.constexpr = triton.next_power_of_2(blocks)
    group = tl.arange(0, padded_blocks)
    if PREPARE_FP8:
        lane32 = tl.arange(0, 32)
        offsets32 = group[:, None] * 32 + lane32[None, :]
        if blocks == padded_blocks:
            x = tl.load(source + offsets32).to(tl.float32)
        else:
            x = tl.load(source + offsets32, group[:, None] < blocks, 0.0).to(tl.float32)
        x = _prep_fp8_block(x)
        if _HAS_EXTRACT_SLICE:
            x_lo = extract_slice(x, (0, 0), (padded_blocks, 16), (1, 1))
            x_hi = extract_slice(x, (0, 16), (padded_blocks, 16), (1, 1))
        else:
            lo_idx = tl.broadcast_to(tl.arange(0, 16)[None, :], (padded_blocks, 16))
            x_lo = tl.gather(x, lo_idx, 1)
            x_hi = tl.gather(x, lo_idx + 16, 1)
    else:
        lane = tl.arange(0, 16)
        offsets = group[:, None] * 32 + lane[None, :]
        if blocks == padded_blocks:
            x_lo = tl.load(source + offsets).to(tl.float32)
            x_hi = tl.load(source + offsets + 16).to(tl.float32)
        else:
            active = group[:, None] < blocks
            x_lo = tl.load(source + offsets, active, 0.0).to(tl.float32)
            x_hi = tl.load(source + offsets + 16, active, 0.0).to(tl.float32)
    if FP16_CODES:
        # Each FP16 code stores 256 + byte = 256 + lo + 16*hi; masking bits 0..5
        # via signed int16 (& -64) isolates fp16(256 + 16*hi) without uint16.
        x_hi_delta = x_hi * 0.0625 - x_lo
        bias = -8.0 * tl.sum(x_lo, axis=1) - 24.0 * tl.sum(x_hi, axis=1)
    else:
        x_hi_delta = x_hi - 16.0 * x_lo
        bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
    return x_lo, x_hi_delta, bias


@triton.jit
def _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, col_start,
                            K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                            TILE_K: tl.constexpr, WIDTH: tl.constexpr, STAGES: tl.constexpr = 2,
                            FP16_CODES: tl.constexpr = False):
    blocks: tl.constexpr = K // 32
    groups: tl.constexpr = TILE_K // 32
    block_bytes: tl.constexpr = 34 if FP16_CODES else 18
    if N * (blocks * block_bytes) > 2**31:
        tile = tile.to(tl.int64)
    block_base = tile * blocks
    if FP16_CODES:
        code_base = weight.to(tl.pointer_type(tl.float16))
        scales = code_base + N * (K // 2)
    else:
        code_base = weight
        scales = (weight + N * (K // 2)).to(tl.pointer_type(tl.float16))
    cols = col_start + tl.arange(0, WIDTH)
    if groups == 1:
        acc = tl.zeros((WIDTH,), tl.float32)
        lane16 = tl.arange(0, 16)
        for group in tl.range(0, blocks, num_stages=STAGES):
            block = block_base + group
            codes = tl.load(code_base + block * (16 * TILE_N) + lane16[:, None] * TILE_N + cols[None, :])
            scale = tl.load(scales + block * TILE_N + cols)
            lo = _slice_planar_2d(x_lo, group, 1, 16).reshape((16, 1))
            hi = _slice_planar_2d(x_hi_delta, group, 1, 16).reshape((16, 1))
            correction = _slice_planar_1d(bias, group, 1)
            if FP16_CODES:
                high_code = (codes.to(tl.int16, bitcast=True) & -64).to(tl.float16, bitcast=True).to(tl.float32)
                packed = codes.to(tl.float32)
            else:
                packed = codes.to(tl.float16).to(tl.float32)
                high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32)
            products = tl.fma(packed, lo, high_code * hi)
            acc = tl.fma(tl.sum(products, axis=0) + correction, scale.to(tl.float32), acc)
        return acc
    acc = tl.zeros((groups, WIDTH), tl.float32)
    code_lanes = tl.arange(0, groups * 16)
    group_lanes = tl.arange(0, groups)
    for group in tl.range(0, blocks, groups, num_stages=STAGES):
        block = block_base + group
        codes = tl.load(code_base + block * (16 * TILE_N) + code_lanes[:, None] * TILE_N + cols[None, :])
        scale = tl.load(scales + block * TILE_N + group_lanes[:, None] * TILE_N + cols[None, :])
        if FP16_CODES:
            high_code = (
                (codes.to(tl.int16, bitcast=True) & -64)
                .to(tl.float16, bitcast=True)
                .to(tl.float32)
                .reshape((groups, 16, WIDTH))
            )
            packed = codes.to(tl.float32).reshape((groups, 16, WIDTH))
        else:
            packed = codes.to(tl.float16).to(tl.float32).reshape((groups, 16, WIDTH))
            high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((groups, 16, WIDTH))
        lo = _slice_planar_2d(x_lo, group, groups, 16)
        hi = _slice_planar_2d(x_hi_delta, group, groups, 16)
        correction = _slice_planar_1d(bias, group, groups)
        products = tl.fma(packed, lo[:, :, None], high_code * hi[:, :, None])
        acc = tl.fma(tl.sum(products, axis=1) + correction[:, None], scale.to(tl.float32), acc)
    return tl.sum(acc, axis=0)


@triton.jit
def tiled_planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                           TILE_K: tl.constexpr, TAIL_N: tl.constexpr = 0,
                           PREPARE_FP8: tl.constexpr = False, STAGES: tl.constexpr = 2,
                           FP16_CODES: tl.constexpr = False):
    x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8, FP16_CODES)
    tiles: tl.constexpr = N // TILE_N
    full_tiles = tiles // row_step * row_step if TAIL_N else tiles
    cols = tl.arange(0, TILE_N)
    for tile in tl.range(row_start, full_tiles, row_step):
        if N > 2**31:
            tile = tile.to(tl.int64)
        logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, 0,
                                         K, N, TILE_N, TILE_K, TILE_N, STAGES, FP16_CODES)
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
                                             K, N, TILE_N, TILE_K, TAIL_N, STAGES, FP16_CODES)
            tl.store(destination + tile * TILE_N + col_start + tl.arange(0, TAIL_N), logits)


@triton.jit
def inline_f16_q4_0_gemv(source, weight, partials, task, K: tl.constexpr, N: tl.constexpr,
                         TILE_N: tl.constexpr, SPLITS: tl.constexpr, GROUP_TILE: tl.constexpr = 1,
                         STAGES: tl.constexpr = 1):
    groups: tl.constexpr = K // 32
    tiles_per_split: tl.constexpr = triton.cdiv(groups // GROUP_TILE, SPLITS)
    groups_per_split: tl.constexpr = tiles_per_split * GROUP_TILE
    act_groups: tl.constexpr = triton.next_power_of_2(groups_per_split)
    tile = task // SPLITS
    split = task % SPLITS
    start = split * groups_per_split
    count = tl.minimum(groups_per_split, groups - start)
    lane = tl.arange(0, 16)
    g_idx = tl.arange(0, act_groups)
    offsets = (start + g_idx[:, None]) * 32 + lane[None, :]
    if groups == act_groups * SPLITS:
        xlo = tl.load(source + offsets).to(tl.float32)
        xhi = tl.load(source + offsets + 16).to(tl.float32)
    else:
        active = g_idx[:, None] < count
        xlo = tl.load(source + offsets, active, 0.0).to(tl.float32)
        xhi = tl.load(source + offsets + 16, active, 0.0).to(tl.float32)
    delta = xhi * 0.0625 - xlo
    correction = -8.0 * tl.sum(xlo, axis=1) - 24.0 * tl.sum(xhi, axis=1)
    weights = weight.to(tl.pointer_type(tl.float16))
    scales = weights + N * (K // 2)
    cols = tl.arange(0, TILE_N)
    code_lanes = tl.arange(0, GROUP_TILE * 16)
    group_lanes = tl.arange(0, GROUP_TILE)
    if N * (groups * 17) > 2**31:
        tile = tile.to(tl.int64)
    acc = tl.zeros((GROUP_TILE, TILE_N), tl.float32)
    for step in tl.range(0, count, GROUP_TILE, num_stages=STAGES):
        block = tile * groups + start + step
        packed = tl.load(weights + (block * 16 + code_lanes[:, None]) * TILE_N + cols[None, :])
        scale = tl.load(scales + (block + group_lanes[:, None]) * TILE_N + cols[None, :]).to(tl.float32)
        a = _slice_planar_2d(xlo, step, GROUP_TILE, 16)
        b = _slice_planar_2d(delta, step, GROUP_TILE, 16)
        bias = _slice_planar_1d(correction, step, GROUP_TILE)
        high = (
            (packed.to(tl.int16, bitcast=True) & -64)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
            .reshape((GROUP_TILE, 16, TILE_N))
        )
        products = tl.fma(packed.to(tl.float32).reshape((GROUP_TILE, 16, TILE_N)), a[:, :, None], high * b[:, :, None])
        acc = tl.fma(tl.sum(products, axis=1) + bias[:, None], scale, acc)
    out = acc.reshape((TILE_N,)) if GROUP_TILE == 1 else tl.sum(acc, axis=0)
    tl.store(partials + task * TILE_N + cols, out)


@triton.jit
def reduce_inline_f16_q4_0_gemv(partials, destination, TILE_N: tl.constexpr, SPLITS: tl.constexpr):
    tile = tl.program_id(0)
    cols = tl.arange(0, TILE_N)
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    values = tl.load(partials + (tile * SPLITS + split[:, None]) * TILE_N + cols[None, :],
                     split[:, None] < SPLITS, 0.0)
    tl.store(destination + tile * TILE_N + cols, tl.sum(values, axis=0))


@triton.jit
def matrix_planar_q4_0_gemv(source, weight, destination, row_start, row_step,
                            K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                            TILE_K: tl.constexpr, PREPARE_FP8: tl.constexpr = False,
                            STAGES: tl.constexpr = 2, FP16_CODES: tl.constexpr = False):
    """Persistent vector GEMV over matrix-planar Q4_0 weights."""
    groups: tl.constexpr = TILE_K // 32
    k_blocks: tl.constexpr = K // 32
    code_stride: tl.constexpr = K // 2
    block_bytes: tl.constexpr = 34 if FP16_CODES else 18
    HOIST_X: tl.constexpr = (not PREPARE_FP8) or (K <= 2048)
    if HOIST_X:
        x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8, FP16_CODES)
    if FP16_CODES:
        code_base = weight.to(tl.pointer_type(tl.float16))
        scales = code_base + N * code_stride
    else:
        code_base = weight
        scales = (weight + N * code_stride).to(tl.pointer_type(tl.float16))
    code_lanes = tl.arange(0, groups * 16)
    group_lanes = tl.arange(0, groups)
    lane32 = tl.arange(0, 32)
    lane16 = tl.arange(0, 16)
    for start in tl.range(row_start * TILE_N, N, row_step * TILE_N):
        rows = start + tl.arange(0, TILE_N)
        row_mask = rows < N
        row_i = rows.to(tl.int64) if N * (k_blocks * block_bytes) > 2**31 else rows
        acc = tl.zeros((TILE_N, groups), tl.float32)
        for k_block in tl.range(0, k_blocks, groups, num_stages=STAGES):
            if HOIST_X:
                lo = _slice_planar_2d(x_lo, k_block, groups, 16)
                hi = _slice_planar_2d(x_hi_delta, k_block, groups, 16)
                correction = _slice_planar_1d(bias, k_block, groups)
            else:
                if PREPARE_FP8:
                    x32 = tl.load(source + (k_block + group_lanes[:, None]) * 32 + lane32[None, :]).to(tl.float32)
                    x32 = _prep_fp8_block(x32)
                    if _HAS_EXTRACT_SLICE:
                        t_lo = extract_slice(x32, (0, 0), (groups, 16), (1, 1))
                        t_hi = extract_slice(x32, (0, 16), (groups, 16), (1, 1))
                    else:
                        lidx = tl.broadcast_to(lane16[None, :], (groups, 16))
                        t_lo = tl.gather(x32, lidx, 1)
                        t_hi = tl.gather(x32, lidx + 16, 1)
                else:
                    x_off = (k_block + group_lanes[:, None]) * 32 + lane16[None, :]
                    t_lo = tl.load(source + x_off).to(tl.float32)
                    t_hi = tl.load(source + x_off + 16).to(tl.float32)
                lo = t_lo
                if FP16_CODES:
                    hi = t_hi * 0.0625 - t_lo
                    correction = -8.0 * tl.sum(t_lo, axis=1) - 24.0 * tl.sum(t_hi, axis=1)
                else:
                    hi = t_hi - 16.0 * t_lo
                    correction = -8.0 * tl.sum(t_lo + t_hi, axis=1)
            code_ptr = code_base + row_i[:, None] * code_stride + k_block * 16 + code_lanes[None, :]
            scale_ptr = scales + row_i[:, None] * k_blocks + k_block + group_lanes[None, :]
            if N % TILE_N:
                codes = tl.load(code_ptr, row_mask[:, None], other=0)
                scale = tl.load(scale_ptr, row_mask[:, None], other=0.0).to(tl.float32)
            else:
                codes = tl.load(code_ptr)
                scale = tl.load(scale_ptr).to(tl.float32)
            if FP16_CODES:
                high_code = (
                    (codes.to(tl.int16, bitcast=True) & -64)
                    .to(tl.float16, bitcast=True)
                    .to(tl.float32)
                    .reshape((TILE_N, groups, 16))
                )
                packed = codes.to(tl.float32).reshape((TILE_N, groups, 16))
            else:
                packed = codes.to(tl.float16).to(tl.float32).reshape((TILE_N, groups, 16))
                high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((TILE_N, groups, 16))
            products = tl.fma(packed, lo[None, :, :], high_code * hi[None, :, :])
            acc = tl.fma(tl.sum(products, axis=2) + correction[None, :], scale, acc)
        tl.store(destination + rows, tl.sum(acc, axis=1), mask=row_mask if N % TILE_N else None)
