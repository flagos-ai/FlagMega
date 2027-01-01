# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed IQ4_XS projection of the selected expert rows with FP32 activations."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.iq4_codebook import (
    _flagmega_iq4_value as ptx_iq4_value,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value


@triton.jit
def _byte_projection(activation, row_base, row_mask, K: tl.constexpr, TILE_N: tl.constexpr,
                     SOURCE_FEATURE_STRIDE: tl.constexpr, SOURCE_BY_ROW: tl.constexpr = False):
    group = tl.arange(0, 8)
    byte = tl.arange(0, 16)
    accum = tl.full((TILE_N,), 0.0, tl.float32)

    for block in tl.range(K // 256):
        header = row_base + block * 136
        scale_bits = tl.load(header, row_mask, other=0).to(tl.uint16)
        scale_bits |= tl.load(header + 1, row_mask, other=0).to(tl.uint16) << 8
        scale = scale_bits.to(tl.float16, bitcast=True).to(tl.float32)
        scale_hi = tl.load(header + 2, row_mask, other=0).to(tl.uint32)
        scale_hi |= tl.load(header + 3, row_mask, other=0).to(tl.uint32) << 8
        scale_lo = tl.load(header[:, None] + 4 + group[None, :] // 2, row_mask[:, None], other=0).to(tl.uint32)
        factor = ((scale_hi[:, None] >> (2 * group[None, :])) & 3) << 4
        factor |= (scale_lo >> (4 * (group[None, :] % 2))) & 15
        multiplier = scale[:, None] * (factor.to(tl.float32) - 32.0)

        offset = group[:, None] * 16 + byte[None, :]
        payload = tl.load(header[:, None, None] + 8 + offset[None, :, :], row_mask[:, None, None], other=0)
        value_index = block * 256 + group[:, None] * 32 + byte[None, :]
        value_address = (activation[:, None, None] if SOURCE_BY_ROW else activation) + (
            value_index[None, :, :] * SOURCE_FEATURE_STRIDE
        )
        value_lo = tl.load(value_address).to(tl.float32)
        value_hi = tl.load(value_address + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
        weight_lo = multiplier[:, :, None] * iq4_value(payload & 15)
        weight_hi = multiplier[:, :, None] * iq4_value(payload >> 4)
        products = tl.permute(tl.join(weight_lo * value_lo, weight_hi * value_hi),
                              (0, 1, 3, 2))
        accum += tl.sum(tl.reshape(products, (TILE_N, 256)), axis=1)
    return accum


@triton.jit
def _word_projection(activation, weights, row_offset, row_mask, K: tl.constexpr, TILE_N: tl.constexpr,
                     SOURCE_FEATURE_STRIDE: tl.constexpr, ROW_LAYOUT: tl.constexpr, K_LAYOUT: tl.constexpr,
                     SOURCE_BY_ROW: tl.constexpr = False):
    lane = tle.gpu.set_layout(tl.arange(0, 128), K_LAYOUT)
    group = lane // 16
    value_offset = group * 32 + lane % 16
    words = weights.to(tl.pointer_type(tl.uint32))
    accum = tle.gpu.set_layout(tl.full((TILE_N,), 0.0, tl.float32), ROW_LAYOUT)
    for block in tl.range(K // 256):
        byte_offset = row_offset + block * 136
        header = tl.load(words + byte_offset // 4, row_mask, other=0)
        scale_lo = tl.load(words + byte_offset // 4 + 1, row_mask, other=0)
        scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        scale_hi = header >> 16
        factor = ((scale_lo[:, None] >> (4 * group[None, :])) & 15) | (
            ((scale_hi[:, None] >> (2 * group[None, :])) & 3) << 4
        )
        multiplier = scale[:, None] * (factor.to(tl.float32) - 32.0)

        # Four contiguous packed bytes per thread, with one warp holding a whole row.
        payload = tl.multiple_of(weights + byte_offset[:, None] + 8, (1, 4)) + tl.max_contiguous(lane[None, :], (1, 4))
        packed = tl.load(payload, row_mask[:, None], other=0)
        value_index = block * 256 + value_offset
        value_address = (activation[:, None] if SOURCE_BY_ROW else activation) + (
            value_index[None, :] * SOURCE_FEATURE_STRIDE
        )
        value_lo = tl.load(value_address).to(tl.float32)
        value_hi = tl.load(value_address + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
        weight_lo = multiplier * ptx_iq4_value(packed & 15)
        weight_hi = multiplier * ptx_iq4_value(packed >> 4)
        accum += tl.sum(weight_lo * value_lo + weight_hi * value_hi, axis=1)
    return accum


@triton.jit
def grouped_iq4_xs_gemv(
    source, weights, indices, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    INDICES_STRIDE: tl.constexpr, OUTPUT_ROUTE_STRIDE: tl.constexpr, OUTPUT_FEATURE_STRIDE: tl.constexpr,
    ALIGNED_WORDS: tl.constexpr = False,
):
    tl.static_assert(K % 256 == 0)
    tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    task = tl.program_id(0)
    route = task // tiles
    row_offset = tl.arange(0, TILE_N)
    if ALIGNED_WORDS:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [4, 1], [1, 0])
        row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
        k_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
        row_offset = tle.gpu.set_layout(row_offset, row_layout)
    row = (task % tiles) * TILE_N + row_offset
    expert = tl.load(indices + route * INDICES_STRIDE).to(tl.int64)
    valid = (expert >= 0) & (expert < EXPERTS)
    tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
    row_mask = valid & (row < WIDTH)
    weight_offset = (expert * WIDTH + row) * (K // 256 * 136)
    activation = source + route * SOURCE_ROUTE_STRIDE
    if ALIGNED_WORDS:
        accum = _word_projection(activation, weights, weight_offset, row_mask,
                                 K, TILE_N, SOURCE_FEATURE_STRIDE, row_layout, k_layout)
    else:
        accum = _byte_projection(activation, weights + weight_offset, row_mask, K, TILE_N, SOURCE_FEATURE_STRIDE)

    destination = result + route * OUTPUT_ROUTE_STRIDE + row * OUTPUT_FEATURE_STRIDE
    tl.store(destination, accum, row < WIDTH)
