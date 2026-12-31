# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Triton JIT parameters and constexpr names follow the generated launch ABI.
"""Hopper SIMT projections over native GGML blocks.

The row and K slices of a single block layout bind loads, reductions and
stores. Keeping the same slices through the dot avoids layout conversions.
"""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant import iq4_value
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.ggml_dequant_gpu import (
    q8_1_dequantize_1d_128,
)


@triton.jit
def _iq4_xs_tile(source, weight, row, row_mask, K: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr,
                 TILE_N: tl.constexpr, MODE: tl.constexpr, K_LAYOUT: tl.constexpr):
    weight_u8 = weight.to(tl.pointer_type(tl.uint8))
    weight_u16 = weight.to(tl.pointer_type(tl.uint16))
    weight_f16 = weight.to(tl.pointer_type(tl.float16))
    accumulator = tl.full((TILE_N,), 0.0, tl.float32)
    lane = tle.gpu.set_layout(tl.arange(0, 128), K_LAYOUT)
    for start in tl.range(0, K, 128):
        k = start + lane
        group = (k % 256) // 32
        byte = k % 16
        nibble = (k % 32) // 16
        block = row[:, None] * WEIGHT_ROW_STRIDE + (k[None, :] // 256) * 136
        live = row_mask[:, None] & (k[None, :] < K)
        scale_low = tl.load(weight_u8 + block + 4 + group[None, :] // 2, live, other=0)
        scale_high = tl.load(weight_u16 + (block + 2) // 2, live, other=0)
        delta = tl.load(weight_f16 + block // 2, live, other=0.0).to(tl.float32)
        packed = tl.load(weight_u8 + block + 8 + group[None, :] * 16 + byte[None, :], live, other=0)
        value = tl.load(source + k, k < K, other=0.0).to(tl.float32)
        scale_code = ((scale_low >> ((group[None, :] % 2) * 4)) & 15) | (
            ((scale_high >> (group[None, :] * 2)) & 3) << 4
        )
        scale = scale_code.to(tl.float32) - 32.0
        code = tl.where(nibble[None, :] == 0, packed & 15, packed >> 4)
        if MODE != "none":
            value = q8_1_dequantize_1d_128(value, group % 4, MODE == "ggml_q8_1_fp32")
        accumulator += tl.sum(delta * scale * iq4_value(code) * value[None, :], axis=1)
    return accumulator


@triton.jit
def q8_1_codes_scale_sum(x, AXIS: tl.constexpr):
    maximum = tl.max(tl.abs(x), axis=AXIS)
    inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    normalizer = inverse if AXIS == 0 else inverse[:, None]
    codes = libdevice.round(x * normalizer).to(tl.int32)
    return codes, scale, tl.sum(codes, axis=AXIS).to(tl.float32) * scale


@triton.jit
def _q4_q5_k_tile(source, weight, row, row_mask, K: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr,
                  TILE_N: tl.constexpr, Q5: tl.constexpr, MODE: tl.constexpr, K_LAYOUT: tl.constexpr,
                  prepared_codes=None, prepared_group_values=None):
    block_bytes: tl.constexpr = 176 if Q5 else 144
    low_offset: tl.constexpr = 48 if Q5 else 16
    weight_u8 = weight.to(tl.pointer_type(tl.uint8))
    weight_f16 = weight.to(tl.pointer_type(tl.float16))
    accumulator = tl.full((TILE_N,), 0.0, tl.float32)
    lane = tle.gpu.set_layout(tl.arange(0, 32), K_LAYOUT)
    for start in tl.range(0, K, 128):
        strip_sum = tl.full((TILE_N,), 0.0, tl.float32)
        for step in tl.static_range(4):
            # Q5_K DS4 combines even groups and odd groups in separate pairs.
            sub = step // 2 + 2 * (step % 2) if Q5 and MODE == "ggml_q8_1_ds4" else step
            k_sub = start + sub * 32
            group = (k_sub % 256) // 32
            k = k_sub + lane
            base = row * WEIGHT_ROW_STRIDE + (k_sub // 256) * block_bytes
            row_live = row_mask & (k_sub < K)
            delta = tl.load(weight_f16 + base // 2, row_live, other=0.0).to(tl.float32)
            delta_min = tl.load(weight_f16 + (base + 2) // 2, row_live, other=0.0).to(tl.float32)
            scales = weight_u8 + base + 4 + group % 4
            s0 = tl.load(scales, row_live, other=0)
            s1 = tl.load(scales + 4, row_live, other=0)
            s2 = tl.load(scales + 8, row_live, other=0)
            sc = tl.where(group < 4, s0 & 63, (s2 & 15) | ((s0 >> 2) & 48))
            mn = tl.where(group < 4, s1 & 63, (s2 >> 4) | ((s1 >> 2) & 48))
            weight_scale = delta * sc.to(tl.float32)
            weight_min = delta_min * mn.to(tl.float32)

            live = row_mask[:, None] & (k[None, :] < K)
            packed = tl.load(
                weight_u8 + base[:, None] + low_offset + (group // 2) * 32 + lane[None, :], live, other=0,
            )
            code = tl.where(group % 2 == 0, packed & 15, packed >> 4)
            if Q5:
                high = tl.load(weight_u8 + base[:, None] + 16 + lane[None, :], live, other=0)
                code |= ((high >> group) & 1) << 4
            if MODE == "ggml_q8_1_fp32" or MODE == "ggml_q8_1_ds4":
                if prepared_codes is None:
                    # Keep Q8 reductions and the dot on the same K slice.
                    x = tle.gpu.set_layout(tl.load(source + k, k < K, other=0.0), K_LAYOUT).to(tl.float32)
                    codes, scale, group_sum = q8_1_codes_scale_sum(x, 0)
                    if MODE == "ggml_q8_1_ds4":
                        # GGML stores the scale and code sum as independent half values.
                        scale = scale.to(tl.float16).to(tl.float32)
                        group_sum = group_sum.to(tl.float16).to(tl.float32)
                else:
                    codes = tle.gpu.set_layout(tl.load(prepared_codes + k), K_LAYOUT)
                    group_offset = k_sub // 32
                    scale = tl.load(prepared_group_values + group_offset).to(tl.float32)
                    group_sum = tl.load(prepared_group_values + K // 32 + group_offset).to(tl.float32)
                dot = tl.sum(code.to(tl.int32) * codes[None, :], axis=1)
                contribution = weight_scale * (dot.to(tl.float32) * scale) - weight_min * group_sum
            else:
                x = tle.gpu.set_layout(tl.load(source + k, k < K, other=0.0), K_LAYOUT).to(tl.float32)
                if MODE == "ggml_q8_1":
                    maximum = tl.max(tl.abs(x), axis=0)
                    scale = maximum * (1.0 / 127.0)
                    x = libdevice.round(x / tl.where(scale > 0.0, scale, 1.0)) * scale.to(tl.float16).to(tl.float32)
                products = (weight_scale[:, None] * code.to(tl.float32) - weight_min[:, None]) * x[None, :]
                contribution = tl.sum(products, axis=1)
            if step % 2 == 0:
                first_in_pair = contribution
            else:
                strip_sum += first_in_pair + contribution
        accumulator += strip_sum
    return accumulator


@triton.jit
def native_projection(
    source, weight, result, tokens,
    WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
    SOURCE_ROW_STRIDE: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr, OUTPUT_ROW_STRIDE: tl.constexpr,
    ENCODING: tl.constexpr, MODE: tl.constexpr, gate=None, GATES: tl.constexpr = 0, active_columns=None,
    prepared_codes=None, prepared_group_values=None,
):
    """Run one row tile per task with the same layout for projection and fanout."""
    tl.static_assert(ENCODING == "iq4_xs" or ENCODING == "q4_k" or ENCODING == "q5_k")
    if ENCODING == "iq4_xs":
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [16, 2], [1, 4], [0, 1])
    else:
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    k_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    row_offsets = tle.gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    tiles: tl.constexpr = (WIDTH + TILE_N - 1) // TILE_N
    pid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    for task in tl.range(pid, tokens * tiles, stride):
        token = task // tiles
        row = (task % tiles) * TILE_N + row_offsets
        row_mask = row < (WIDTH if active_columns is None else active_columns)
        activation = source + token * SOURCE_ROW_STRIDE
        if ENCODING == "iq4_xs":
            projected = _iq4_xs_tile(activation, weight, row, row_mask, K, WEIGHT_ROW_STRIDE, TILE_N, MODE, k_layout)
        else:
            projected = _q4_q5_k_tile(
                activation, weight, row, row_mask, K, WEIGHT_ROW_STRIDE, TILE_N, ENCODING == "q5_k", MODE, k_layout,
                prepared_codes, prepared_group_values,
            )
        destination = result + token * OUTPUT_ROW_STRIDE
        if GATES:
            for field in tl.static_range(GATES):
                coefficient = tl.load(gate + token * GATES + field)
                gated = libdevice.mul_rn(projected, coefficient)
                tl.store(destination + field * WIDTH + row, gated, row_mask)
        else:
            tl.store(destination + row, projected, row_mask)
