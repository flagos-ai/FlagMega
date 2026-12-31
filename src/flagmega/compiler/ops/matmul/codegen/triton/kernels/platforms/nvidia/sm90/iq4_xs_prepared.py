# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Singleton IQ4_XS projection with shared FP32 Q8_1 preparation."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant_gpu import q8_1_dequantize_1d_128


@triton.jit
def _iq4_xs_packed_rows(prepared, weights, row, lane, acc, WIDTH: tl.constexpr, K: tl.constexpr,
                        WEIGHT_ROW_STRIDE: tl.constexpr):
    active = row < WIDTH
    group = lane // 16
    row_base = weights.to(tl.pointer_type(tl.uint8)) + row.to(tl.int64) * WEIGHT_ROW_STRIDE
    for block in tl.range(K // 256):
        header = row_base + block * 136
        low = tl.load(header, active, 0).to(tl.int16)
        high = tl.load(header + 1, active, 0).to(tl.int16)
        scale = (low | (high << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        scale_hi = tl.load(header + 2, active, 0).to(tl.int32)
        scale_hi |= tl.load(header + 3, active, 0).to(tl.int32) << 8
        scale_lo = tl.load(header[:, None] + 4 + group[None, :] // 2, active[:, None], 0).to(tl.int32)
        factor = ((scale_hi[:, None] >> (2 * group[None, :])) & 3) << 4
        factor |= (scale_lo >> (4 * (group[None, :] % 2))) & 15
        delta = scale[:, None] * (factor.to(tl.float32) - 32.0)
        packed = tl.load(header[:, None] + 8 + lane[None, :], active[:, None], 0).to(tl.int32)
        k = block * 256 + group * 32 + lane % 16
        xlo = tl.load(prepared + k)
        xhi = tl.load(prepared + k + 16)
        wlo = delta * iq4_value(packed & 15)
        whi = delta * iq4_value(packed >> 4)
        acc += wlo * xlo[None, :] + whi * xhi[None, :]
    return tl.sum(acc, axis=1)


@triton.jit
def iq4_xs_prepared(source, weight, output, prepared, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                    WEIGHT_ROW_STRIDE: tl.constexpr, PHASE: tl.constexpr):
    tl.static_assert(TILE_N == 1 or TILE_N == 2 or TILE_N == 4)
    tl.static_assert(K % 256 == 0)
    lane = tl.arange(0, 128)
    if PHASE == "prepare":
        offset = tl.program_id(0) * 128 + lane
        value = tl.load(source + offset).to(tl.float32)
        tl.store(prepared + offset, q8_1_dequantize_1d_128(value, lane // 32, FP32=True))
    elif TILE_N != 1:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [TILE_N, 1], [1, 0])
        rows = tle.gpu.set_layout(tl.arange(0, TILE_N), tle.gpu.SlicedEncoding(1, layout))
        lanes = tle.gpu.set_layout(lane, tle.gpu.SlicedEncoding(0, layout))
        row = tl.program_id(0) * TILE_N + rows
        acc = tle.gpu.set_layout(tl.full((TILE_N, 128), 0.0, tl.float32), layout)
        value = _iq4_xs_packed_rows(prepared, weight, row, lanes, acc, WIDTH, K, WEIGHT_ROW_STRIDE)
        tl.store(output + row, value, row < WIDTH)
    else:
        row = tl.program_id(0)
        weights = weight.to(tl.pointer_type(tl.uint8))
        acc = tl.full((128,), 0.0, tl.float32)
        group = lane // 16
        for block in tl.range(K // 256):
            header = weights + row.to(tl.int64) * WEIGHT_ROW_STRIDE + block * 136
            scale_bits = tl.load(header).to(tl.int16) | (tl.load(header + 1).to(tl.int16) << 8)
            scale = scale_bits.to(tl.float16, bitcast=True).to(tl.float32)
            scale_hi = tl.load(header + 2).to(tl.int32) | (tl.load(header + 3).to(tl.int32) << 8)
            scale_lo = tl.load(header + 4 + group // 2).to(tl.int32)
            factor = (((scale_hi >> (2 * group)) & 3) << 4) | ((scale_lo >> (4 * (group % 2))) & 15)
            delta = scale * (factor.to(tl.float32) - 32.0)
            packed = tl.load(header + 8 + lane).to(tl.int32)
            k = block * 256 + group * 32 + lane % 16
            xlo = tl.load(prepared + k)
            xhi = tl.load(prepared + k + 16)
            wlo = delta * iq4_value(packed & 15)
            whi = delta * iq4_value(packed >> 4)
            acc += wlo * xlo + whi * xhi
        tl.store(output + row, tl.sum(acc, axis=0), row < WIDTH)
