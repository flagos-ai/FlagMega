# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper expert fusions with FP32 activations and native GGML weight bytes."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm90.grouped_iq4_xs import (
    _byte_projection,
    _word_projection,
)


@triton.jit
def routed_gate_up(
    source, gate, up, ids, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, WARPS: tl.constexpr,
    SOURCE_FEATURE_STRIDE: tl.constexpr, GATE_EXPERT_STRIDE: tl.constexpr, GATE_ROW_STRIDE: tl.constexpr,
    UP_EXPERT_STRIDE: tl.constexpr, UP_ROW_STRIDE: tl.constexpr, IDS_STRIDE: tl.constexpr,
    RESULT_ROUTE_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    ALIGNED_GATE: tl.constexpr, ALIGNED_UP: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    task = tl.program_id(0)
    route = task // tiles
    expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
    valid = (expert >= 0) & (expert < EXPERTS)
    tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [WARPS, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    k_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    row = task % tiles * TILE_N + tle.gpu.set_layout(tl.arange(0, TILE_N), row_layout)
    mask = valid & (row < WIDTH)
    gate_offset = expert * GATE_EXPERT_STRIDE + row * GATE_ROW_STRIDE
    up_offset = expert * UP_EXPERT_STRIDE + row * UP_ROW_STRIDE
    if ALIGNED_GATE:
        g = _word_projection(source, gate, gate_offset, mask, K, TILE_N,
                             SOURCE_FEATURE_STRIDE, row_layout, k_layout)
    else:
        g = _byte_projection(source, gate + gate_offset, mask, K, TILE_N, SOURCE_FEATURE_STRIDE)
    if ALIGNED_UP:
        u = _word_projection(source, up, up_offset, mask, K, TILE_N,
                             SOURCE_FEATURE_STRIDE, row_layout, k_layout)
    else:
        u = _byte_projection(source, up + up_offset, mask, K, TILE_N, SOURCE_FEATURE_STRIDE)
    destination = result + route * RESULT_ROUTE_STRIDE + row * RESULT_FEATURE_STRIDE
    tl.store(destination, (g * tl.sigmoid(g)) * u, row < WIDTH)


@triton.jit
def _q5_projection(source, bank, byte_offset, valid, K: tl.constexpr, ROWS: tl.constexpr,
                   SOURCE_FEATURE_STRIDE: tl.constexpr, ROW_LAYOUT: tl.constexpr, K_LAYOUT: tl.constexpr):
    lane = tle.gpu.set_layout(tl.arange(0, 128), K_LAYOUT)
    group_half = lane // 32
    within_group = lane % 32
    sums = tle.gpu.set_layout(tl.full((ROWS,), 0.0, tl.float32), ROW_LAYOUT)
    for block in tl.static_range(K // 256):
        base = bank + byte_offset + block * 176
        d_lo = tl.load(base, valid, other=0).to(tl.uint16)
        d_hi = tl.load(base + 1, valid, other=0).to(tl.uint16)
        m_lo = tl.load(base + 2, valid, other=0).to(tl.uint16)
        m_hi = tl.load(base + 3, valid, other=0).to(tl.uint16)
        d = (d_lo | (d_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        m = (m_lo | (m_hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)
        packed = tl.load(base[:, None] + 48 + lane[None, :], valid[:, None], other=0)
        high = tl.load(base[:, None] + 16 + within_group[None, :], valid[:, None], other=0)
        for half in tl.static_range(2):
            group = group_half * 2 + half
            scale_addr = base[:, None] + 4 + group[None, :] % 4
            lower = tl.load(scale_addr, valid[:, None], other=0)
            upper = tl.load(scale_addr + 4, valid[:, None], other=0)
            middle = tl.load(scale_addr + 8, valid[:, None], other=0)
            scale = tl.where(group[None, :] < 4, lower & 63, (middle & 15) | ((lower >> 2) & 48))
            minimum = tl.where(group[None, :] < 4, upper & 63, (middle >> 4) | ((upper >> 2) & 48))
            low_bits = packed & 15 if half == 0 else packed >> 4
            code = low_bits | (((high >> group[None, :]) & 1) << 4)
            weight = d[:, None] * scale.to(tl.float32) * code.to(tl.float32) - m[:, None] * minimum.to(tl.float32)
            feature = block * 256 + group * 32 + within_group
            activation = tl.load(source[:, None] + feature[None, :] * SOURCE_FEATURE_STRIDE)
            sums += tl.sum(weight * activation, axis=1)
    return sums


@triton.jit
def routed_down(
    source, weights, ids, scores, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, WARPS: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    WEIGHT_EXPERT_STRIDE: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr, SCORES_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    Q5: tl.constexpr, ALIGNED_WEIGHT: tl.constexpr,
):
    # Spread routes across warps to limit live packed weights per thread.
    rows_per_cta: tl.constexpr = 8 * TILE_N
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [WARPS, 1], [1, 0])
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    k_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    index = tle.gpu.set_layout(tl.arange(0, rows_per_cta), row_layout)
    route = index // TILE_N
    row_start = tl.program_id(0) * TILE_N
    row = row_start + index % TILE_N
    expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
    valid = (expert >= 0) & (expert < EXPERTS)
    tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
    mask = valid & (row < WIDTH)
    offset = expert * WEIGHT_EXPERT_STRIDE + row * WEIGHT_ROW_STRIDE
    activation = source + route * SOURCE_ROUTE_STRIDE
    if Q5:
        projected = _q5_projection(
            activation, weights, offset, mask, K, rows_per_cta, SOURCE_FEATURE_STRIDE, row_layout, k_layout,
        )
    elif ALIGNED_WEIGHT:
        projected = _word_projection(
            activation, weights, offset, mask, K, rows_per_cta, SOURCE_FEATURE_STRIDE, row_layout, k_layout, True,
        )
    else:
        projected = _byte_projection(
            activation, weights + offset, mask, K, rows_per_cta, SOURCE_FEATURE_STRIDE, True,
        )
    score = tl.load(scores + route * SCORES_STRIDE)
    weighted = libdevice.mul_rn(projected, score)
    reduced = tl.sum(tl.reshape(weighted, (8, TILE_N)), axis=0)
    destination = row_start + tl.arange(0, TILE_N)
    tl.store(result + destination * RESULT_FEATURE_STRIDE, reduced, destination < WIDTH)
