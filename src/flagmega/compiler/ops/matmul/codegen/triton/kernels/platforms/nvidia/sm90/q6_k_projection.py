# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT constexpr names follow the generated launch ABI.
"""Packed Q6_K projection with the portable Q8_1 rounding and lane order."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm90.q6_k_dot import q6_k_paired_gemv


@triton.jit
def _prepare_q8_1(source, prepared, K: tl.constexpr, PACKED: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    group_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    group = 4 * tl.program_id(0) + tle.gpu.set_layout(tl.arange(0, 4), group_layout)
    lane = tle.gpu.set_layout(tl.arange(0, 32), lane_layout)
    offset = group[:, None] * 32 + lane[None, :]
    value = tl.load(source + offset, offset < K, other=0).to(tl.float32)
    scale = tl.div_rn(tl.max(tl.abs(value), axis=1), 127.0)
    units = tl.div_rn(value, tl.where(scale > 0, scale, 1.0)[:, None])
    absolute = tl.abs(units)
    integral = tl.floor(absolute)
    code = tl.where(units < 0, -1.0, 1.0) * (integral + (absolute - integral >= 0.5))
    code = tl.clamp(code, -127.0, 127.0)
    scale = scale.to(tl.float16).to(tl.float32)
    if PACKED:
        tl.store(prepared.to(tl.pointer_type(tl.int8)) + offset, code.to(tl.int8), offset < K)
        tl.store(prepared + K // 4 + group, scale, group < K // 32)
    else:
        tl.store(prepared + offset, code * scale[:, None], offset < K)


@triton.jit
def _gemv(prepared, weight, output, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
          WEIGHT_ROW_STRIDE: tl.constexpr, WARPS: tl.constexpr):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    row = tl.program_id(0) * TILE_N + tle.gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    lane = tle.gpu.set_layout(tl.arange(0, 32), lane_layout)
    live = row < WIDTH
    weights_u8 = weight.to(tl.pointer_type(tl.uint8))
    weights_i8 = weight.to(tl.pointer_type(tl.int8))
    weights_f16 = weight.to(tl.pointer_type(tl.float16))
    row_offset = row.to(tl.int64) * WEIGHT_ROW_STRIDE
    acc = tle.gpu.set_layout(tl.full((TILE_N, 32), 0.0, tl.float32), layout)
    for block in tl.range(0, K // 256):
        row_base = row_offset + block * 210
        delta = tl.load(weights_f16 + (row_base + 208) // 2, live, other=0).to(tl.float32)
        for half in tl.static_range(2):
            address = row_base[:, None] + lane[None, :]
            high = tl.load(weights_u8 + address + 128 + half * 32, live[:, None], other=0).to(tl.int32)
            low_even = tl.load(weights_u8 + address + half * 64, live[:, None], other=0).to(tl.int32)
            low_odd = tl.load(weights_u8 + address + half * 64 + 32, live[:, None], other=0).to(tl.int32)
            for part in tl.static_range(4):
                low = low_even if part % 2 == 0 else low_odd
                code = (((low >> (4 * (part // 2))) & 15) | (((high >> (2 * part)) & 3) << 4)) - 32
                factor = tl.load(
                    weights_i8 + row_base[:, None] + 192 + half * 8 + part * 2 + lane[None, :] // 16,
                    live[:, None], other=0,
                ).to(tl.float32)
                x = tl.load(prepared + block * 256 + half * 128 + part * 32 + lane)
                w = (delta[:, None] * factor) * code
                acc += w * x[None, :]
    tl.store(output + row, tl.sum(acc, axis=1), live)


@triton.jit
def q6_k_projection(source, weight, output, prepared, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                    WEIGHT_ROW_STRIDE: tl.constexpr, PHASE: tl.constexpr,
                    ALIGNED_WORDS: tl.constexpr = False, WARPS: tl.constexpr = 4):
    paired: tl.constexpr = ALIGNED_WORDS and K % 512 == 0
    if PHASE == "prepare":
        _prepare_q8_1(source, prepared, K, paired)
    elif paired:
        q6_k_paired_gemv(prepared, weight, output, WIDTH, K, TILE_N, WEIGHT_ROW_STRIDE, WARPS)
    else:
        _gemv(prepared, weight, output, WIDTH, K, TILE_N, WEIGHT_ROW_STRIDE, WARPS)
