# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Singleton IQ4_XS projection with shared FP32 Q8_1 preparation."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.iq4_codebook import (
    _flagmega_iq4_value as ptx_iq4_value,
)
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
def _iq4_xs_wide_rows(prepared, weight, output, WIDTH: tl.constexpr, K: tl.constexpr,
                      WEIGHT_ROW_STRIDE: tl.constexpr, ALIGNED_WORDS: tl.constexpr):
    # Each warp reduces four independent rows, with four contiguous K lanes per thread.
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    k_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    row = tl.program_id(0) * 16 + tle.gpu.set_layout(tl.arange(0, 16), row_layout)
    lane = tle.gpu.set_layout(tl.arange(0, 128), k_layout)
    live = row < WIDTH
    bytes_base = weight.to(tl.pointer_type(tl.uint8))
    acc = tle.gpu.set_layout(tl.full((16,), 0.0, tl.float32), row_layout)
    for start in tl.range(0, K, 128):
        k = start + lane
        group = (k % 256) // 32
        byte = group * 16 + lane % 16
        offset = row.to(tl.int64) * WEIGHT_ROW_STRIDE + (start // 256) * 136
        if ALIGNED_WORDS:
            tl.static_assert(WEIGHT_ROW_STRIDE % 4 == 0)
            words = weight.to(tl.pointer_type(tl.uint32))
            header = tl.load(words + offset // 4, live, other=0)
            low = tl.load(words + offset // 4 + 1, live, other=0)
        else:
            header = tle.gpu.set_layout(tl.full((16,), 0, tl.uint32), row_layout)
            low = tle.gpu.set_layout(tl.full((16,), 0, tl.uint32), row_layout)
            for slot in tl.static_range(4):
                high_byte = tl.load(bytes_base + offset + slot, live, other=0).to(tl.uint32)
                low_byte = tl.load(bytes_base + offset + 4 + slot, live, other=0).to(tl.uint32)
                header |= high_byte << (8 * slot)
                low |= low_byte << (8 * slot)
        delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        code = (((header[:, None] >> (16 + 2 * group[None, :])) & 3) << 4) | (
            (low[:, None] >> (4 * group[None, :])) & 15
        )
        scale = delta[:, None] * (code.to(tl.float32) - 32.0)
        payload = bytes_base + offset[:, None] + 8
        byte = byte[None, :]
        if ALIGNED_WORDS:
            payload = tl.multiple_of(payload, (1, 4))
            byte = tl.max_contiguous(byte, (1, 4))
        packed = tl.load(payload + byte, live[:, None], other=0)
        nibble = tl.where(lane[None, :] % 32 < 16, packed & 15, packed >> 4)
        value = tl.load(prepared + k)
        acc += tl.sum(scale * ptx_iq4_value(nibble) * value[None, :], axis=1)
    tl.store(output + row, acc, live)


@triton.jit
def iq4_xs_prepared(source, weight, output, prepared, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                    WEIGHT_ROW_STRIDE: tl.constexpr, PHASE: tl.constexpr, ALIGNED_WORDS: tl.constexpr = False):
    tl.static_assert(TILE_N == 1 or TILE_N == 2 or TILE_N == 4 or TILE_N == 16)
    tl.static_assert(K % 256 == 0)
    lane = tl.arange(0, 128)
    if PHASE == "prepare":
        offset = tl.program_id(0) * 128 + lane
        value = tl.load(source + offset).to(tl.float32)
        tl.store(prepared + offset, q8_1_dequantize_1d_128(value, lane // 32, FP32=True))
    elif TILE_N == 16:
        _iq4_xs_wide_rows(prepared, weight, output, WIDTH, K, WEIGHT_ROW_STRIDE, ALIGNED_WORDS)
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
