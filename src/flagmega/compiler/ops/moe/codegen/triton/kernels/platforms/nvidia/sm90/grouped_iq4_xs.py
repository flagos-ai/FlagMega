# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed IQ4_XS projection of the selected expert rows with FP32 activations."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value


@triton.jit
def grouped_iq4_xs_gemv(
    source, weights, indices, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    INDICES_STRIDE: tl.constexpr, OUTPUT_ROUTE_STRIDE: tl.constexpr, OUTPUT_FEATURE_STRIDE: tl.constexpr,
):
    tl.static_assert(K % 256 == 0)
    tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    task = tl.program_id(0)
    route = task // tiles
    row = (task % tiles) * TILE_N + tl.arange(0, TILE_N)
    expert = tl.load(indices + route * INDICES_STRIDE).to(tl.int64)
    valid = (expert >= 0) & (expert < EXPERTS)
    tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
    row_mask = valid & (row < WIDTH)
    row_base = weights + (expert * WIDTH + row) * (K // 256 * 136)
    activation = source + route * SOURCE_ROUTE_STRIDE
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
        value_lo = tl.load(activation + value_index * SOURCE_FEATURE_STRIDE).to(tl.float32)
        value_hi = tl.load(activation + (value_index + 16) * SOURCE_FEATURE_STRIDE).to(tl.float32)
        weight_lo = multiplier[:, :, None] * iq4_value(payload & 15)
        weight_hi = multiplier[:, :, None] * iq4_value(payload >> 4)
        products = tl.permute(tl.join(weight_lo * value_lo[None, :, :], weight_hi * value_hi[None, :, :]),
                              (0, 1, 3, 2))
        accum += tl.sum(tl.reshape(products, (TILE_N, 256)), axis=1)

    destination = result + route * OUTPUT_ROUTE_STRIDE + row * OUTPUT_FEATURE_STRIDE
    tl.store(destination, accum, row < WIDTH)
