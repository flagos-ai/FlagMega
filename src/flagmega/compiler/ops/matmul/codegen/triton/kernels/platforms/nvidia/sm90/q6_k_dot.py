# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper warp dot products for pairs of native Q6_K blocks."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a


@triton.jit
def _shuffle(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [word, lane], dtype=tl.uint32, is_pure=False, pack=1,
    )


@triton.jit
def _second_block_words(left, right, lane):
    # The second 210-byte block starts in the upper half of lane 20's word.
    low_source = tl.where(lane < 20, right, left)
    high_source = tl.where(lane == 20, right, low_source)
    low = _shuffle(low_source, (lane + 20) & 31)
    high = _shuffle(high_source, (lane + 21) & 31)
    return (low >> 16) | (high << 16)


@triton.jit
def _half_dot(low_words, metadata, lane, codes, q8_scale, HALF: tl.constexpr):
    low = _shuffle(low_words, 16 * HALF + (lane & 15))
    high = _shuffle(metadata, 8 * HALF + (lane & 7))
    factors = _shuffle(metadata, 16 + 2 * HALF + (lane >> 4))
    low = (low >> ((lane >> 4) * 4)) & 0x0F0F0F0F
    high = ((high >> ((lane >> 3) * 2)) & 0x03030303) << 4
    # Recenter each of the four unsigned Q6 codes without borrowing across bytes.
    signed_codes = ((((low | high) | 0x80808080) - 0x20202020) ^ 0x80808080).to(tl.int32)
    factor = (factors >> (((lane >> 2) & 3) * 8)).to(tl.int8).to(tl.int32)
    return (dp4a(signed_codes, codes, 0) * factor).to(tl.float32) * q8_scale


@triton.jit
def _block_dot(low_words, metadata, lanes, lane, codes, scales, first_group, acc):
    delta = _shuffle(metadata, 20).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    value_0 = tl.load(codes + first_group * 8 + lane)
    value_1 = tl.load(codes + first_group * 8 + 32 + lane)
    scale_0 = tl.load(scales + first_group + (lane >> 3))
    scale_1 = tl.load(scales + first_group + 4 + (lane >> 3))
    lo = _half_dot(low_words, metadata, lanes, value_0[None, :], scale_0[None, :], 0)
    hi = _half_dot(low_words, metadata, lanes, value_1[None, :], scale_1[None, :], 1)
    return tl.fma(lo + hi, delta, acc)


@triton.jit
def q6_k_paired_gemv(prepared, weight, output, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr,
                     WEIGHT_ROW_STRIDE: tl.constexpr, WARPS: tl.constexpr):
    tl.static_assert(K % 512 == 0 and WEIGHT_ROW_STRIDE % 4 == 0)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    lane = tle.gpu.set_layout(tl.arange(0, 32), lane_layout)
    lanes = tl.broadcast_to(lane[None, :], (TILE_N, 32))
    row = tl.program_id(0) * TILE_N + tle.gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    active = row < WIDTH
    words = weight.to(tl.pointer_type(tl.uint32))
    row_base = row.to(tl.int64)[:, None] * (WEIGHT_ROW_STRIDE // 4) + lanes
    codes = prepared.to(tl.pointer_type(tl.int32))
    scales = prepared + K // 4
    acc = tle.gpu.set_layout(tl.full((TILE_N, 32), 0.0, tl.float32), layout)
    for pair in tl.range(K // 512):
        offset = row_base + pair * 105
        w0 = tl.load(words + offset, active[:, None], 0, eviction_policy="evict_first")
        w1 = tl.load(words + offset + 32, active[:, None], 0, eviction_policy="evict_first")
        first_group = pair * 16
        acc = _block_dot(w0, w1, lanes, lane, codes, scales, first_group, acc)
        w2 = tl.load(words + offset + 64, active[:, None], 0, eviction_policy="evict_first")
        w3 = tl.load(words + offset + 96, active[:, None] & (lanes < 9), 0, eviction_policy="evict_first")
        second_low = _second_block_words(w1, w2, lanes)
        second_metadata = _second_block_words(w2, w3, lanes)
        acc = _block_dot(second_low, second_metadata, lanes, lane, codes, scales, first_group + 8, acc)
    tl.store(output + row, tl.sum(acc, axis=1), active)
