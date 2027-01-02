# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Narrow row-parallel Q4_0 GEMV with shared Q8_1 FP32 preparation."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.packed_q4_projection import (
    burst_q4_0_dot,
    load_q4_burst_activation,
)

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def prepare_q8_1_fp32(source, prepared, K: tl.constexpr):
    lane = tl.arange(0, 32)
    for group in tl.range(tl.program_id(0), K // 32, tl.num_programs(0)):
        offset = group * 32 + lane
        value = tl.load(source + offset).to(tl.float32)
        maximum = tl.max(tl.abs(value), 0)
        inverse = 127.0 / tl.where(maximum > 0, maximum, 1.0)
        scale = tl.where(maximum > 0, 1.0 / inverse, 0.0)
        units = value * inverse
        magnitude = tl.abs(units)
        floor = tl.floor(magnitude)
        code = tl.where(units < 0, -1.0, 1.0) * (floor + (magnitude - floor >= 0.5))
        tl.store(prepared + offset, tl.clamp(code, -127.0, 127.0) * scale)


@triton.jit
def _round_q8_1_half(value, inverse, scale):
    units = value * inverse
    magnitude = tl.abs(units)
    floor = tl.floor(magnitude)
    code = tl.where(units < 0, -1.0, 1.0) * (floor + (magnitude - floor >= 0.5))
    return tl.clamp(code, -127.0, 127.0) * scale


@triton.jit
def _split_narrow_lo_hi(x, GROUPS: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return (
            extract_slice(x, (0, 0), (GROUPS, 16), (1, 1)),
            extract_slice(x, (0, 16), (GROUPS, 16), (1, 1)),
        )
    idx = tl.broadcast_to(tl.arange(0, 16)[None, :], (GROUPS, 16))
    return tl.gather(x, idx, 1), tl.gather(x, idx + 16, 1)


@triton.jit
def _narrow_planar_q4_gemv(prepared, weight, output, K: tl.constexpr, N: tl.constexpr,
                           PREPARE_Q8_1: tl.constexpr, TILE_N: tl.constexpr):
    groups: tl.constexpr = K // 32
    code_stride: tl.constexpr = K // 2
    scales = (weight + N * code_stride).to(tl.pointer_type(tl.float16))
    if K <= 2048 and (groups & (groups - 1)) == 0:
        group = tl.arange(0, groups)
        x = tl.load(prepared + tl.arange(0, K)).to(tl.float32).reshape((groups, 32))
        if PREPARE_Q8_1:
            maximum = tl.max(tl.abs(x), axis=1)[:, None]
            inverse = 127.0 / tl.where(maximum > 0, maximum, 1.0)
            q_scale = tl.where(maximum > 0, 1.0 / inverse, 0.0)
            x = _round_q8_1_half(x, inverse, q_scale)
        x_lo, x_hi = _split_narrow_lo_hi(x, groups)
        x_hi_delta = x_hi - 16.0 * x_lo
        bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
        code_lanes = tl.arange(0, code_stride)
        if TILE_N > 1:
            for row_base in tl.range(tl.program_id(0) * TILE_N, N, tl.num_programs(0) * TILE_N):
                rows = row_base + tl.arange(0, TILE_N)
                row_mask = rows < N
                if N % TILE_N:
                    codes = tl.load(weight + rows[:, None] * code_stride + code_lanes[None, :],
                                    row_mask[:, None], other=0)
                    scale = tl.load(scales + rows[:, None] * groups + group[None, :],
                                    row_mask[:, None], other=0.0).to(tl.float32)
                else:
                    codes = tl.load(weight + rows[:, None] * code_stride + code_lanes[None, :])
                    scale = tl.load(scales + rows[:, None] * groups + group[None, :]).to(tl.float32)
                packed = codes.to(tl.float16).to(tl.float32).reshape((TILE_N, groups, 16))
                high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((TILE_N, groups, 16))
                products = tl.fma(packed, x_lo[None, :, :], high_code * x_hi_delta[None, :, :])
                tl.store(output + rows, tl.sum((tl.sum(products, axis=2) + bias[None, :]) * scale, axis=1),
                         mask=row_mask if N % TILE_N else None)
        else:
            for row in tl.range(tl.program_id(0), N, tl.num_programs(0)):
                codes = tl.load(weight + row * code_stride + code_lanes)
                scale = tl.load(scales + row * groups + group).to(tl.float32)
                packed = codes.to(tl.float16).to(tl.float32).reshape((groups, 16))
                high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((groups, 16))
                products = tl.fma(packed, x_lo, high_code * x_hi_delta)
                tl.store(output + row, tl.sum((tl.sum(products, axis=1) + bias) * scale, axis=0))
    else:
        tile_groups: tl.constexpr = min(groups & -groups, 32)
        group_lane = tl.arange(0, tile_groups)
        code_lanes = tl.arange(0, tile_groups * 16)
        lane = tl.arange(0, 16)
        for row in tl.range(tl.program_id(0), N, tl.num_programs(0)):
            acc = tl.zeros((tile_groups,), tl.float32)
            for g in tl.range(0, groups, tile_groups):
                x_off = (g + group_lane[:, None]) * 32 + lane[None, :]
                x_lo = tl.load(prepared + x_off).to(tl.float32)
                x_hi = tl.load(prepared + x_off + 16).to(tl.float32)
                if PREPARE_Q8_1:
                    maximum = tl.maximum(tl.max(tl.abs(x_lo), axis=1), tl.max(tl.abs(x_hi), axis=1))[:, None]
                    inverse = 127.0 / tl.where(maximum > 0, maximum, 1.0)
                    q_scale = tl.where(maximum > 0, 1.0 / inverse, 0.0)
                    x_lo = _round_q8_1_half(x_lo, inverse, q_scale)
                    x_hi = _round_q8_1_half(x_hi, inverse, q_scale)
                x_hi_delta = x_hi - 16.0 * x_lo
                bias = -8.0 * tl.sum(x_lo + x_hi, axis=1)
                codes = tl.load(weight + row * code_stride + g * 16 + code_lanes)
                scale = tl.load(scales + row * groups + g + group_lane).to(tl.float32)
                packed = codes.to(tl.float16).to(tl.float32).reshape((tile_groups, 16))
                high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((tile_groups, 16))
                products = tl.fma(packed, x_lo, high_code * x_hi_delta)
                acc = tl.fma(tl.sum(products, axis=1) + bias, scale, acc)
            tl.store(output + row, tl.sum(acc, axis=0))


@triton.jit
def narrow_q4_gemv(prepared, weight, output, K: tl.constexpr, N: tl.constexpr,
                   PLANAR: tl.constexpr = False, PREPARE_Q8_1: tl.constexpr = False,
                   TILE_N: tl.constexpr = 1):
    if PLANAR:
        _narrow_planar_q4_gemv(prepared, weight, output, K, N, PREPARE_Q8_1, TILE_N)
    elif K % 512 == 0:
        row_bytes: tl.constexpr = K // 32 * 18
        BLOCKS: tl.constexpr = 16 if K % 1024 == 0 else 8
        x0, x1, x2, x3 = load_q4_burst_activation(prepared, K)
        for row in tl.range(tl.program_id(0), N, tl.num_programs(0)):
            rows = row + tl.arange(0, 1)
            row_mask = rows < N
            row_offsets = rows * row_bytes
            result = burst_q4_0_dot(x0, x1, x2, x3, weight, row_offsets, row_mask, K, BLOCKS)
            tl.store(output + rows, result, row_mask)
    else:
        groups: tl.constexpr = K // 32
        lane = tl.arange(0, 32)
        for row in tl.range(tl.program_id(0), N, tl.num_programs(0)):
            acc = tl.zeros((32,), tl.float32)
            for group in tl.range(0, groups):
                base = weight + (row * groups + group) * 18
                bits = tl.load(base).to(tl.int16) | (tl.load(base + 1).to(tl.int16) << 8)
                scale = bits.to(tl.float16, bitcast=True).to(tl.float32)
                packed = tl.load(base + 2 + lane % 16).to(tl.int32)
                code = ((packed >> (4 * (lane // 16))) & 15) - 8
                value = tl.load(prepared + group * 32 + lane)
                acc += value * (scale * code)
            tl.store(output + row, tl.sum(acc, 0))
