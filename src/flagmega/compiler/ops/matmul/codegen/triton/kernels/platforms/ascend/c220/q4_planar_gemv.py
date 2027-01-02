# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend C220 planar Q4_0 GEMV kernels with 1-wave FP8 prep and FP16-code paths."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.portable.fp8_roundtrip import fp8_roundtrip

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def prepare_q4_fp8_strided(source, prepared, K: tl.constexpr, GROUP_TILE: tl.constexpr = 1,
                           SINGLE_WAVE: tl.constexpr = False):
    groups: tl.constexpr = K // 32
    lane = tl.arange(0, 32)
    if GROUP_TILE > 1 and SINGLE_WAVE:
        g = tl.program_id(0) * GROUP_TILE + tl.arange(0, GROUP_TILE)
        offsets = g[:, None] * 32 + lane[None, :]
        mask = g[:, None] < groups
        x = tl.load(source + offsets, mask, 0.0).to(tl.float32)
        tl.store(prepared + offsets, _prep_fp8_block(x), mask)
    elif GROUP_TILE > 1:
        g_off = tl.arange(0, GROUP_TILE)
        for base in tl.range(tl.program_id(0) * GROUP_TILE, groups, tl.num_programs(0) * GROUP_TILE):
            g = base + g_off
            offsets = g[:, None] * 32 + lane[None, :]
            mask = g[:, None] < groups
            x = tl.load(source + offsets, mask, 0.0).to(tl.float32)
            tl.store(prepared + offsets, _prep_fp8_block(x), mask)
    else:
        for group in tl.range(tl.program_id(0), groups, tl.num_programs(0)):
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
    v = tl.clamp(x * inv_scale, -448.0, 448.0)
    bits = v.to(tl.int32, bitcast=True)
    mag = bits & 0x7fffffff
    normal = (mag + 0x7ffff + ((mag >> 20) & 1)) & 0x7ff00000
    sub = ((tl.abs(v) + 16384.0) - 16384.0).to(tl.int32, bitcast=True)
    payload = tl.where(mag < 0x3c800000, sub, normal)
    rounded = ((bits & -2147483648) | payload).to(tl.float32, bitcast=True) * scale
    return tl.where(x == x, rounded, x)  # noqa: PLR0124


@triton.jit
def _split_lo_hi(x, ROWS: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        x_lo = extract_slice(x, (0, 0), (ROWS, 16), (1, 1))
        x_hi = extract_slice(x, (0, 16), (ROWS, 16), (1, 1))
    else:
        lo_idx = tl.broadcast_to(tl.arange(0, 16)[None, :], (ROWS, 16))
        x_lo = tl.gather(x, lo_idx, 1)
        x_hi = tl.gather(x, lo_idx + 16, 1)
    return x_lo, x_hi


@triton.jit
def _load_planar_q4_activation(source, K: tl.constexpr, PREPARE_FP8: tl.constexpr = False,
                               FP16_CODES: tl.constexpr = False):
    blocks: tl.constexpr = K // 32
    padded_blocks: tl.constexpr = triton.next_power_of_2(blocks)
    group = tl.arange(0, padded_blocks)
    if PREPARE_FP8 or (not FP16_CODES):
        lane32 = tl.arange(0, 32)
        offsets32 = group[:, None] * 32 + lane32[None, :]
        if blocks == padded_blocks:
            x = tl.load(source + offsets32).to(tl.float32)
        else:
            x = tl.load(source + offsets32, group[:, None] < blocks, 0.0).to(tl.float32)
        if PREPARE_FP8:
            x = _prep_fp8_block(x)
        x_lo, x_hi = _split_lo_hi(x, padded_blocks)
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
        return x_lo, x_hi_delta, bias
    return x_lo, x_hi, tl.zeros((padded_blocks,), tl.float32)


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
        for group in tl.range(0, blocks, num_stages=STAGES if STAGES > 0 else None):
            block = block_base + group
            codes = tl.load(code_base + block * (16 * TILE_N) + lane16[:, None] * TILE_N + cols[None, :])
            scale = tl.load(scales + block * TILE_N + cols).to(tl.float32)
            lo = _slice_planar_2d(x_lo, group, 1, 16).reshape((16, 1))
            hi = _slice_planar_2d(x_hi_delta, group, 1, 16).reshape((16, 1))
            if FP16_CODES:
                correction = _slice_planar_1d(bias, group, 1)
                high_code = (codes.to(tl.int16, bitcast=True) & -64).to(tl.float16, bitcast=True).to(tl.float32)
                products = tl.fma(codes.to(tl.float32), lo, high_code * hi)
                acc = tl.fma(tl.sum(products, axis=0) + correction, scale, acc)
            else:
                codes_i16 = codes.to(tl.int16)
                products = ((codes_i16 & 15) - 8).to(tl.float32) * lo
                products = tl.fma(((codes_i16 >> 4) - 8).to(tl.float32), hi, products)
                acc = tl.fma(tl.sum(products, axis=0), scale, acc)
        return acc
    code_lanes = tl.arange(0, groups * 16)
    group_lanes = tl.arange(0, groups)
    if FP16_CODES:
        acc = tl.zeros((groups, WIDTH), tl.float32)
        for group in tl.range(0, blocks, groups, num_stages=STAGES if STAGES > 0 else None):
            block = block_base + group
            codes = tl.load(code_base + block * (16 * TILE_N) + code_lanes[:, None] * TILE_N + cols[None, :])
            scale = tl.load(scales + block * TILE_N + group_lanes[:, None] * TILE_N + cols[None, :]).to(tl.float32)
            high_code = (
                (codes.to(tl.int16, bitcast=True) & -64)
                .to(tl.float16, bitcast=True)
                .to(tl.float32)
                .reshape((groups, 16, WIDTH))
            )
            packed = codes.to(tl.float32).reshape((groups, 16, WIDTH))
            lo = _slice_planar_2d(x_lo, group, groups, 16)
            hi = _slice_planar_2d(x_hi_delta, group, groups, 16)
            correction = _slice_planar_1d(bias, group, groups)
            products = tl.fma(packed, lo[:, :, None], high_code * hi[:, :, None])
            acc = tl.fma(tl.sum(products, axis=1) + correction[:, None], scale, acc)
        return tl.sum(acc, axis=0)
    if blocks == groups:
        block = block_base
        codes = tl.load(code_base + block * (16 * TILE_N) + code_lanes[:, None] * TILE_N + cols[None, :]).to(tl.int16)
        scale = tl.load(scales + block * TILE_N + group_lanes[:, None] * TILE_N + cols[None, :]).to(tl.float32)
        lo = x_lo.reshape((groups * 16,))
        hi = x_hi_delta.reshape((groups * 16,))
        products = tl.fma(
            ((codes >> 4) - 8).to(tl.float32), hi[:, None], ((codes & 15) - 8).to(tl.float32) * lo[:, None]
        )
        return tl.sum(tl.sum(tl.reshape(products, (groups, 16, WIDTH)), axis=1) * scale, axis=0)
    acc = tl.zeros((groups, WIDTH), tl.float32)
    for group in tl.range(0, blocks, groups, num_stages=STAGES if STAGES > 0 else None):
        block = block_base + group
        codes = tl.load(code_base + block * (16 * TILE_N) + code_lanes[:, None] * TILE_N + cols[None, :]).to(tl.int16)
        scale = tl.load(scales + block * TILE_N + group_lanes[:, None] * TILE_N + cols[None, :]).to(tl.float32)
        lo = _slice_planar_2d(x_lo, group, groups, 16).reshape((groups * 16,))
        hi = _slice_planar_2d(x_hi_delta, group, groups, 16).reshape((groups * 16,))
        products = tl.fma(
            ((codes >> 4) - 8).to(tl.float32), hi[:, None], ((codes & 15) - 8).to(tl.float32) * lo[:, None]
        )
        acc = tl.fma(tl.sum(tl.reshape(products, (groups, 16, WIDTH)), axis=1), scale, acc)
    return tl.sum(acc, axis=0)


@triton.jit
def tiled_planar_q4_0_gemv(source, weight, destination, row_start, row_step: tl.constexpr,
                           K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                           TILE_K: tl.constexpr, TAIL_N: tl.constexpr = 0,
                           PREPARE_FP8: tl.constexpr = False, STAGES: tl.constexpr = 2,
                           FP16_CODES: tl.constexpr = False):
    x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8, FP16_CODES)
    tiles: tl.constexpr = N // TILE_N
    full_tiles: tl.constexpr = tiles // row_step * row_step if TAIL_N else tiles
    cols = tl.arange(0, TILE_N)
    if full_tiles == row_step and TAIL_N == 0:
        tile = row_start.to(tl.int64) if N > 2**31 else row_start
        logits = _tiled_planar_q4_0_tile(weight, x_lo, x_hi_delta, bias, tile, 0,
                                         K, N, TILE_N, TILE_K, TILE_N, STAGES, FP16_CODES)
        tl.store(destination + tile * TILE_N + cols, logits)
        return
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
    for step in tl.range(0, count, GROUP_TILE, num_stages=STAGES if STAGES > 0 else None):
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
def _matrix_planar_q4_0_rows(source, code_base, scales, destination, start,
                             x_lo, x_hi_delta, bias,
                             K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                             TILE_K: tl.constexpr, PREPARE_FP8: tl.constexpr,
                             STAGES: tl.constexpr, FP16_CODES: tl.constexpr, HOIST_X: tl.constexpr):
    groups: tl.constexpr = TILE_K // 32
    k_blocks: tl.constexpr = K // 32
    code_stride: tl.constexpr = K // 2
    block_bytes: tl.constexpr = 34 if FP16_CODES else 18
    code_lanes = tl.arange(0, groups * 16)
    group_lanes = tl.arange(0, groups)
    lane32 = tl.arange(0, 32)
    lane16 = tl.arange(0, 16)
    rows = start + tl.arange(0, TILE_N)
    row_mask = rows < N
    row_i = rows.to(tl.int64) if N * (k_blocks * block_bytes) > 2**31 else rows
    if FP16_CODES:
        acc = tl.zeros((TILE_N, groups), tl.float32)
        for k_block in tl.range(0, k_blocks, groups, num_stages=STAGES if STAGES > 0 else None):
            if HOIST_X:
                lo = _slice_planar_2d(x_lo, k_block, groups, 16)
                hi = _slice_planar_2d(x_hi_delta, k_block, groups, 16)
                correction = _slice_planar_1d(bias, k_block, groups)
            else:
                if PREPARE_FP8:
                    x32 = tl.load(source + (k_block + group_lanes[:, None]) * 32 + lane32[None, :]).to(tl.float32)
                    t_lo, t_hi = _split_lo_hi(_prep_fp8_block(x32), groups)
                else:
                    x_off = (k_block + group_lanes[:, None]) * 32 + lane16[None, :]
                    t_lo = tl.load(source + x_off).to(tl.float32)
                    t_hi = tl.load(source + x_off + 16).to(tl.float32)
                lo = t_lo
                hi = t_hi * 0.0625 - t_lo
                correction = -8.0 * tl.sum(t_lo, axis=1) - 24.0 * tl.sum(t_hi, axis=1)
            code_ptr = code_base + row_i[:, None] * code_stride + k_block * 16 + code_lanes[None, :]
            scale_ptr = scales + row_i[:, None] * k_blocks + k_block + group_lanes[None, :]
            if N % TILE_N:
                codes = tl.load(code_ptr, row_mask[:, None], other=0)
                scale = tl.load(scale_ptr, row_mask[:, None], other=0.0).to(tl.float32)
            else:
                codes = tl.load(code_ptr)
                scale = tl.load(scale_ptr).to(tl.float32)
            high_code = (
                (codes.to(tl.int16, bitcast=True) & -64)
                .to(tl.float16, bitcast=True)
                .to(tl.float32)
                .reshape((TILE_N, groups, 16))
            )
            packed = codes.to(tl.float32).reshape((TILE_N, groups, 16))
            products = tl.fma(packed, lo[None, :, :], high_code * hi[None, :, :])
            acc = tl.fma(tl.sum(products, axis=2) + correction[None, :], scale, acc)
        tl.store(destination + rows, tl.sum(acc, axis=1), mask=row_mask if N % TILE_N else None)
    else:
        acc = tl.zeros((TILE_N, groups * 16), tl.float32)
        for k_block in tl.range(0, k_blocks, groups, num_stages=STAGES if STAGES > 0 else None):
            if HOIST_X:
                lo = _slice_planar_2d(x_lo, k_block, groups, 16).reshape((groups * 16,))
                hi = _slice_planar_2d(x_hi_delta, k_block, groups, 16).reshape((groups * 16,))
            else:
                x32 = tl.load(source + (k_block + group_lanes[:, None]) * 32 + lane32[None, :]).to(tl.float32)
                if PREPARE_FP8:
                    x32 = _prep_fp8_block(x32)
                t_lo, t_hi = _split_lo_hi(x32, groups)
                lo = t_lo.reshape((groups * 16,))
                hi = t_hi.reshape((groups * 16,))
            code_ptr = code_base + row_i[:, None] * code_stride + k_block * 16 + code_lanes[None, :]
            scale_ptr = scales + row_i[:, None] * k_blocks + k_block + group_lanes[None, :]
            if N % TILE_N:
                codes = tl.load(code_ptr, row_mask[:, None], other=0).to(tl.int16)
                scale = tl.load(scale_ptr, row_mask[:, None], other=0.0).to(tl.float32)
            else:
                codes = tl.load(code_ptr).to(tl.int16)
                scale = tl.load(scale_ptr).to(tl.float32)
            products = ((codes & 15) - 8).to(tl.float32) * lo[None, :]
            products = tl.fma(((codes >> 4) - 8).to(tl.float32), hi[None, :], products)
            expanded = tl.reshape(tl.broadcast_to(scale[:, :, None], (TILE_N, groups, 16)), (TILE_N, groups * 16))
            acc = tl.fma(products, expanded, acc)
        tl.store(destination + rows, tl.sum(acc, axis=1), mask=row_mask if N % TILE_N else None)


@triton.jit
def matrix_planar_q4_0_gemv(source, weight, destination, row_start, row_step: tl.constexpr,
                            K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
                            TILE_K: tl.constexpr, PREPARE_FP8: tl.constexpr = False,
                            STAGES: tl.constexpr = 2, FP16_CODES: tl.constexpr = False):
    """Persistent vector GEMV over matrix-planar Q4_0 weights."""
    code_stride: tl.constexpr = K // 2
    HOIST_X: tl.constexpr = (K <= 8192) and ((not PREPARE_FP8) or (K <= 2048))
    if HOIST_X:
        x_lo, x_hi_delta, bias = _load_planar_q4_activation(source, K, PREPARE_FP8, FP16_CODES)
    else:
        x_lo = source
        x_hi_delta = source
        bias = source
    if FP16_CODES:
        code_base = weight.to(tl.pointer_type(tl.float16))
        scales = code_base + N * code_stride
    else:
        code_base = weight
        scales = (weight + N * code_stride).to(tl.pointer_type(tl.float16))
    if row_step * TILE_N >= N:
        _matrix_planar_q4_0_rows(
            source, code_base, scales, destination, row_start * TILE_N,
            x_lo, x_hi_delta, bias, K, N, TILE_N, TILE_K, PREPARE_FP8, STAGES, FP16_CODES, HOIST_X,
        )
        return
    for start in tl.range(row_start * TILE_N, N, row_step * TILE_N):
        _matrix_planar_q4_0_rows(
            source, code_base, scales, destination, start,
            x_lo, x_hi_delta, bias, K, N, TILE_N, TILE_K, PREPARE_FP8, STAGES, FP16_CODES, HOIST_X,
        )
