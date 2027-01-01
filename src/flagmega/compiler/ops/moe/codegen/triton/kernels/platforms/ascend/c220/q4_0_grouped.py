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
    if ALIGNED_HEADER and K % 512 == 0:
        SUB_N: tl.constexpr = min(TILE_N, 8)
        BLOCKS: tl.constexpr = 16 if K % 1024 == 0 else 8
        WORDS: tl.constexpr = 9
        BURST_WORDS: tl.constexpr = triton.next_power_of_2(BLOCKS * WORDS)
        word_lane = tl.arange(0, BURST_WORDS)
        block_lane = tl.arange(0, BLOCKS)
        packed_lane = tl.arange(0, BLOCKS * 8)
        scale_index = tl.broadcast_to((block_lane * WORDS)[None, :], (SUB_N, BLOCKS))
        code_index = (packed_lane >> 3) * WORDS + 1 + (packed_lane & 7)
        code_index = tl.broadcast_to(code_index[None, :], (SUB_N, BLOCKS * 8))
        lane8 = tl.arange(0, 8)
        weights_f16 = weights.to(tl.pointer_type(tl.float16))
        row_words: tl.constexpr = (K // 32) * WORDS
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, ROUTES * n_tiles)):
            route = tile // n_tiles
            expert = tl.load(indices + route * INDICES_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
            src = source + route * SOURCE_ROUTE_STRIDE
            tile_row_start = (tile % n_tiles) * TILE_N
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_row_start + sub + tl.arange(0, SUB_N)
                row_mask = (rows < WIDTH) & valid
                row_word_base = (expert * WIDTH + rows) * row_words
                acc = tl.zeros((SUB_N, BLOCKS), tl.float32)
                for first_block in tl.range(0, K // 32, BLOCKS):
                    words = tl.load(
                        weights_f16 + row_word_base[:, None] + first_block * WORDS + word_lane[None, :],
                        row_mask[:, None] & (word_lane[None, :] < BLOCKS * WORDS),
                        other=0.0,
                    )
                    scales = tl.gather(words, scale_index, 1).to(tl.float32)
                    codes = tl.reshape(tl.gather(words, code_index, 1), (SUB_N, BLOCKS, 8)).to(tl.int16, bitcast=True)
                    x_base = (first_block + block_lane[:, None]) * 32 + lane8[None, :] * 2
                    even_x = tl.load(src + x_base * SOURCE_FEATURE_STRIDE).to(tl.float32)
                    odd_x = tl.load(src + (x_base + 1) * SOURCE_FEATURE_STRIDE).to(tl.float32)
                    even_x_hi = tl.load(src + (x_base + 16) * SOURCE_FEATURE_STRIDE).to(tl.float32)
                    odd_x_hi = tl.load(src + (x_base + 17) * SOURCE_FEATURE_STRIDE).to(tl.float32)
                    products = ((codes & 15) - 8).to(tl.float32) * even_x[None, :, :]
                    products += (((codes >> 8) & 15) - 8).to(tl.float32) * odd_x[None, :, :]
                    products += (((codes >> 4) & 15) - 8).to(tl.float32) * even_x_hi[None, :, :]
                    products += (((codes >> 12) & 15) - 8).to(tl.float32) * odd_x_hi[None, :, :]
                    acc += scales * tl.sum(products, axis=2)
                dst = result + route * OUTPUT_ROUTE_STRIDE + rows * OUTPUT_FEATURE_STRIDE
                tl.store(dst, tl.sum(acc, axis=1), rows < WIDTH)
    else:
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
            reduced = tl.sum(acc, axis=2) if ACCUMULATE_LANES else acc
            dst = result + route * OUTPUT_ROUTE_STRIDE + rows * OUTPUT_FEATURE_STRIDE
            tl.store(dst, tl.sum(reduced, axis=1), rows < WIDTH)
