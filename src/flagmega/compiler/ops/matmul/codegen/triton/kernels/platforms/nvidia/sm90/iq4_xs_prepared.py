# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Singleton IQ4_XS projection with shared FP32 Q8_1 preparation."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant_gpu import q8_1_dequantize_1d_128


@triton.jit
def iq4_xs_prepared(source, weight, output, prepared, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                    WEIGHT_ROW_STRIDE: tl.constexpr, PHASE: tl.constexpr):
    tl.static_assert(TILE_N == 1)
    tl.static_assert(K % 256 == 0)
    lane = tl.arange(0, 128)
    if PHASE == "prepare":
        offset = tl.program_id(0) * 128 + lane
        value = tl.load(source + offset).to(tl.float32)
        tl.store(prepared + offset, q8_1_dequantize_1d_128(value, lane // 32, FP32=True))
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
