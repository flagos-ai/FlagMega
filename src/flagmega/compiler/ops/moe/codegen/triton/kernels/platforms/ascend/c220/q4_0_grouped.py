# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector-core projection of selected native Q4_0 expert rows."""

import triton
import triton.language as tl


@triton.jit
def grouped_q4_0_gemv(
    source, weights, indices, result,
    EXPERTS: tl.constexpr, ROUTES: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr, TILES_PER_PROGRAM: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    INDICES_STRIDE: tl.constexpr, OUTPUT_ROUTE_STRIDE: tl.constexpr, OUTPUT_FEATURE_STRIDE: tl.constexpr,
    ACCUMULATE_LANES: tl.constexpr = False, ALIGNED_HEADER: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    first_tile = tl.program_id(0) * TILES_PER_PROGRAM
    for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, ROUTES * n_tiles)):
        route = tile // n_tiles
        rows = (tile % n_tiles) * TILE_N + tl.arange(0, TILE_N)
        expert = tl.load(indices + route * INDICES_STRIDE).to(tl.int64)
        valid = (expert >= 0) & (expert < EXPERTS)
        tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
        row_mask = (rows < WIDTH) & valid
        row_base = (expert * WIDTH + rows) * (K // 32 * 18)
        src = source + route * SOURCE_ROUTE_STRIDE
        groups = tl.arange(0, 8)
        lanes = tl.arange(0, 16)
        accumulator_shape: tl.constexpr = (TILE_N, 8, 16) if ACCUMULATE_LANES else (TILE_N, 8)
        acc = tl.zeros(accumulator_shape, tl.float32)
        for first_block in tl.range(0, K // 32, 8):
            blocks = first_block + groups
            active = row_mask[:, None] & (blocks[None, :] < K // 32)
            header_offset = row_base[:, None] + blocks[None, :] * 18
            header = weights + header_offset
            if ALIGNED_HEADER:
                scale = tl.load(weights.to(tl.pointer_type(tl.float16)) + header_offset // 2, active, 0.0)
            else:
                low = tl.load(header, active, 0).to(tl.int16)
                high = tl.load(header + 1, active, 0).to(tl.int16)
                scale = (low | (high << 8)).to(tl.float16, bitcast=True)
            scale = scale.to(tl.float32)
            packed = tl.load(header[:, :, None] + 2 + lanes[None, None, :], active[:, :, None], 0).to(tl.int16)
            k = blocks[:, None] * 32 + lanes[None, :]
            xlo = tl.load(src + k * SOURCE_FEATURE_STRIDE, k < K, 0.0).to(tl.float32)
            xhi = tl.load(src + (k + 16) * SOURCE_FEATURE_STRIDE, k + 16 < K, 0.0).to(tl.float32)
            wlo = scale[:, :, None] * ((packed & 15) - 8).to(tl.float32)
            whi = scale[:, :, None] * ((packed >> 4) - 8).to(tl.float32)
            products = wlo * xlo[None, :, :] + whi * xhi[None, :, :]
            if ACCUMULATE_LANES:
                acc += products
            else:
                acc += tl.sum(products, axis=2)
        # Keep decoded weights and products in FP32 while reducing each lane once.
        reduced = tl.sum(acc, axis=2) if ACCUMULATE_LANES else acc
        dst = result + route * OUTPUT_ROUTE_STRIDE + rows * OUTPUT_FEATURE_STRIDE
        tl.store(dst, tl.sum(reduced, axis=1), rows < WIDTH)
