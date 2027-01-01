# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Narrow row-parallel Q4_0 GEMV with shared Q8_1 FP32 preparation."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.packed_q4_projection import (
    burst_q4_0_dot,
    load_q4_burst_activation,
)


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
def narrow_q4_gemv(prepared, weight, output, K: tl.constexpr, N: tl.constexpr):
    if K % 512 == 0:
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
