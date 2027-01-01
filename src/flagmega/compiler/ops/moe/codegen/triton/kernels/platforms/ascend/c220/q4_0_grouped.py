# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector-core projection of selected native Q4_0 expert rows."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def _slice_grouped_2d(table, start, COUNT: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (start, 0), (COUNT, 16), (1, 1))
    indices = tl.broadcast_to((start + tl.arange(0, COUNT))[:, None], (COUNT, 16))
    return tl.gather(table, indices, 0)


@triton.jit
def _slice_grouped_1d(table, start, COUNT: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (start,), (COUNT,), (1,))
    return tl.gather(table, start + tl.arange(0, COUNT), 0)


@triton.jit
def grouped_q4_0_gemv(
    source, weights, indices, result,
    EXPERTS: tl.constexpr, ROUTES: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr, TILES_PER_PROGRAM: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    INDICES_STRIDE: tl.constexpr, OUTPUT_ROUTE_STRIDE: tl.constexpr, OUTPUT_FEATURE_STRIDE: tl.constexpr,
    ACCUMULATE_LANES: tl.constexpr = False, ALIGNED_HEADER: tl.constexpr = False,
    PLANAR: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    first_tile = tl.program_id(0) * TILES_PER_PROGRAM
    if PLANAR:
        SUB_N: tl.constexpr = min(TILE_N, 16)
        k_groups: tl.constexpr = K // 32
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 16)
        code_stride: tl.constexpr = K // 2
        expert_stride: tl.constexpr = WIDTH * (k_groups * 18)
        scale_offset: tl.constexpr = WIDTH * code_stride
        code_lanes = tl.arange(0, GROUPS * 16)
        group_lanes = tl.arange(0, GROUPS)
        lane16 = tl.arange(0, 16)
        if SOURCE_ROUTE_STRIDE == 0:
            padded_k: tl.constexpr = triton.next_power_of_2(k_groups)
            all_g = tl.arange(0, padded_k)
            x_off = (all_g[:, None] * 32 + lane16[None, :]) * SOURCE_FEATURE_STRIDE
            if k_groups == padded_k:
                hoist_lo = tl.load(source + x_off).to(tl.float32)
                hoist_hi = tl.load(source + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
            else:
                g_mask = all_g[:, None] < k_groups
                hoist_lo = tl.load(source + x_off, g_mask, 0.0).to(tl.float32)
                hoist_hi = tl.load(source + x_off + 16 * SOURCE_FEATURE_STRIDE, g_mask, 0.0).to(tl.float32)
            hoist_delta = hoist_hi - 16.0 * hoist_lo
            hoist_bias = -8.0 * tl.sum(hoist_lo + hoist_hi, axis=1)
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, ROUTES * n_tiles)):
            route = tile // n_tiles
            expert = tl.load(indices + route * INDICES_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Grouped matmul expert index is outside the weight bank")
            expert_codes = weights + expert * expert_stride
            expert_scales = (expert_codes + scale_offset).to(tl.pointer_type(tl.float16))
            tile_row_start = (tile % n_tiles) * TILE_N
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_row_start + sub + tl.arange(0, SUB_N)
                row_mask = (rows < WIDTH) & valid
                acc = tl.zeros((SUB_N, GROUPS), tl.float32)
                for first_block in tl.range(0, k_groups, GROUPS):
                    code_ptr = expert_codes + rows[:, None] * code_stride + first_block * 16 + code_lanes[None, :]
                    scale_ptr = expert_scales + rows[:, None] * k_groups + first_block + group_lanes[None, :]
                    if WIDTH % SUB_N:
                        codes = tl.load(code_ptr, row_mask[:, None], other=0)
                        scale = tl.load(scale_ptr, row_mask[:, None], other=0.0).to(tl.float32)
                    else:
                        codes = tl.load(code_ptr)
                        scale = tl.load(scale_ptr).to(tl.float32)
                    packed = codes.reshape((SUB_N, GROUPS, 16))
                    if SOURCE_ROUTE_STRIDE == 0:
                        lo = _slice_grouped_2d(hoist_lo, first_block, GROUPS)
                        hi = _slice_grouped_2d(hoist_delta, first_block, GROUPS)
                        corr = _slice_grouped_1d(hoist_bias, first_block, GROUPS)
                    else:
                        src = source + route * SOURCE_ROUTE_STRIDE
                        x_off = ((first_block + group_lanes[:, None]) * 32 + lane16[None, :]) * SOURCE_FEATURE_STRIDE
                        xlo = tl.load(src + x_off).to(tl.float32)
                        xhi = tl.load(src + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
                        lo = xlo
                        hi = xhi - 16.0 * xlo
                        corr = -8.0 * tl.sum(xlo + xhi, axis=1)
                    high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
                    products = tl.fma(packed.to(tl.float32), lo[None, :, :], high_code * hi[None, :, :])
                    acc = tl.fma(tl.sum(products, axis=2) + corr[None, :], scale, acc)
                dst = result + route * OUTPUT_ROUTE_STRIDE + rows * OUTPUT_FEATURE_STRIDE
                tl.store(dst, tl.sum(acc, axis=1), mask=rows < WIDTH if WIDTH % SUB_N else None)
    elif ALIGNED_HEADER and K % 512 == 0:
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
