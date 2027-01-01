# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector-core fused Q4_0 routed expert gate/up and down/combine kernels."""

import triton
import triton.language as tl

from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_grouped import (
    _slice_grouped_1d,
    _slice_grouped_2d,
)


@triton.jit
def _q4_planar_dot_step(codes, scale, lo, hi, corr, TILE_N: tl.constexpr, GROUPS: tl.constexpr):
    packed = codes.reshape((TILE_N, GROUPS, 16))
    high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
    products = tl.fma(packed.to(tl.float32), lo[None, :, :], high_code * hi[None, :, :])
    return (tl.sum(products, axis=2) + corr[None, :]) * scale


@triton.jit
def routed_q4_0_gate_up_planar(
    source, gate, up, ids, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr, TILES_PER_PROGRAM: tl.constexpr,
    SOURCE_FEATURE_STRIDE: tl.constexpr,
    GATE_EXPERT_STRIDE: tl.constexpr, GATE_ROW_STRIDE: tl.constexpr,
    UP_EXPERT_STRIDE: tl.constexpr, UP_ROW_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr, RESULT_ROUTE_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    PLANAR: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    ROUTES: tl.constexpr = 8
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    first_tile = tl.program_id(0) * TILES_PER_PROGRAM
    k_groups: tl.constexpr = K // 32
    lane16 = tl.arange(0, 16)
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

    if PLANAR:
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 32 if TILE_N <= 8 else 16)
        code_stride: tl.constexpr = K // 2
        scale_offset: tl.constexpr = WIDTH * code_stride
        code_lanes = tl.arange(0, GROUPS * 16)
        group_lanes = tl.arange(0, GROUPS)
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, ROUTES * n_tiles)):
            route = tile // n_tiles
            expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Routed expert index is outside the weight bank")
            rows = (tile % n_tiles) * TILE_N + tl.arange(0, TILE_N)
            row_mask = (rows < WIDTH) & valid
            gate_codes = gate + expert * GATE_EXPERT_STRIDE
            gate_scales = (gate_codes + scale_offset).to(tl.pointer_type(tl.float16))
            up_codes = up + expert * UP_EXPERT_STRIDE
            up_scales = (up_codes + scale_offset).to(tl.pointer_type(tl.float16))
            acc_g = tl.zeros((TILE_N, GROUPS), tl.float32)
            acc_u = tl.zeros((TILE_N, GROUPS), tl.float32)
            for first_block in tl.range(0, k_groups, GROUPS):
                lo = _slice_grouped_2d(hoist_lo, first_block, GROUPS)
                hi = _slice_grouped_2d(hoist_delta, first_block, GROUPS)
                corr = _slice_grouped_1d(hoist_bias, first_block, GROUPS)
                c_off = rows[:, None] * code_stride + first_block * 16 + code_lanes[None, :]
                s_off = rows[:, None] * k_groups + first_block + group_lanes[None, :]
                if WIDTH % TILE_N:
                    g_c = tl.load(gate_codes + c_off, row_mask[:, None], other=0)
                    g_s = tl.load(gate_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32)
                else:
                    g_c = tl.load(gate_codes + c_off)
                    g_s = tl.load(gate_scales + s_off).to(tl.float32)
                acc_g += _q4_planar_dot_step(g_c, g_s, lo, hi, corr, TILE_N, GROUPS)
                if WIDTH % TILE_N:
                    u_c = tl.load(up_codes + c_off, row_mask[:, None], other=0)
                    u_s = tl.load(up_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32)
                else:
                    u_c = tl.load(up_codes + c_off)
                    u_s = tl.load(up_scales + s_off).to(tl.float32)
                acc_u += _q4_planar_dot_step(u_c, u_s, lo, hi, corr, TILE_N, GROUPS)
            g_val = tl.sum(acc_g, axis=1)
            u_val = tl.sum(acc_u, axis=1)
            out = (g_val * tl.sigmoid(g_val)) * u_val
            dst = result + route * RESULT_ROUTE_STRIDE + rows * RESULT_FEATURE_STRIDE
            tl.store(dst, out, mask=rows < WIDTH if WIDTH % TILE_N else None)
    else:
        groups = tl.arange(0, 8)
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, ROUTES * n_tiles)):
            route = tile // n_tiles
            expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Routed expert index is outside the weight bank")
            rows = (tile % n_tiles) * TILE_N + tl.arange(0, TILE_N)
            row_mask = (rows < WIDTH) & valid
            g_base = expert * GATE_EXPERT_STRIDE + rows * GATE_ROW_STRIDE
            u_base = expert * UP_EXPERT_STRIDE + rows * UP_ROW_STRIDE
            acc_g = tl.zeros((TILE_N, 8), tl.float32)
            acc_u = tl.zeros((TILE_N, 8), tl.float32)
            for first_block in tl.range(0, k_groups, 8):
                blocks = first_block + groups
                active = row_mask[:, None] & (blocks[None, :] < k_groups)
                lo = _slice_grouped_2d(hoist_lo, first_block, 8)
                hi = _slice_grouped_2d(hoist_delta, first_block, 8)
                corr = _slice_grouped_1d(hoist_bias, first_block, 8)
                g_hdr = gate + g_base[:, None] + blocks[None, :] * 18
                g_s = (tl.load(g_hdr, active, 0).to(tl.int16) | (tl.load(g_hdr + 1, active, 0).to(tl.int16) << 8)).to(
                    tl.float16, bitcast=True,
                ).to(tl.float32)
                g_p = tl.load(g_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0)
                g_h = (g_p.to(tl.int16) >> 4).to(tl.float32)
                acc_g = tl.fma(
                    tl.sum(tl.fma(g_p.to(tl.float32), lo[None, :, :], g_h * hi[None, :, :]), axis=2) + corr[None, :],
                    g_s, acc_g,
                )
                u_hdr = up + u_base[:, None] + blocks[None, :] * 18
                u_s = (tl.load(u_hdr, active, 0).to(tl.int16) | (tl.load(u_hdr + 1, active, 0).to(tl.int16) << 8)).to(
                    tl.float16, bitcast=True,
                ).to(tl.float32)
                u_p = tl.load(u_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0)
                u_h = (u_p.to(tl.int16) >> 4).to(tl.float32)
                acc_u = tl.fma(
                    tl.sum(tl.fma(u_p.to(tl.float32), lo[None, :, :], u_h * hi[None, :, :]), axis=2) + corr[None, :],
                    u_s, acc_u,
                )
            g_val = tl.sum(acc_g, axis=1)
            u_val = tl.sum(acc_u, axis=1)
            out = (g_val * tl.sigmoid(g_val)) * u_val
            dst = result + route * RESULT_ROUTE_STRIDE + rows * RESULT_FEATURE_STRIDE
            tl.store(dst, out, rows < WIDTH)


@triton.jit
def routed_q4_0_down_planar(
    source, weight, ids, scores, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr, TILES_PER_PROGRAM: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    WEIGHT_EXPERT_STRIDE: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr, SCORES_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    PLANAR: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    ROUTES: tl.constexpr = 8
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    first_tile = tl.program_id(0) * TILES_PER_PROGRAM
    k_groups: tl.constexpr = K // 32
    lane16 = tl.arange(0, 16)

    if PLANAR:
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 16)
        code_stride: tl.constexpr = K // 2
        scale_offset: tl.constexpr = WIDTH * code_stride
        code_lanes = tl.arange(0, GROUPS * 16)
        group_lanes = tl.arange(0, GROUPS)
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, n_tiles)):
            rows = tile * TILE_N + tl.arange(0, TILE_N)
            row_valid = rows < WIDTH
            acc = tl.zeros((TILE_N, GROUPS), tl.float32)
            for route in tl.range(0, ROUTES):
                expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
                valid = (expert >= 0) & (expert < EXPERTS)
                tl.device_assert(valid, "Routed expert index is outside the weight bank")
                score = tl.load(scores + route * SCORES_STRIDE).to(tl.float32)
                src = source + route * SOURCE_ROUTE_STRIDE
                expert_codes = weight + expert * WEIGHT_EXPERT_STRIDE
                expert_scales = (expert_codes + scale_offset).to(tl.pointer_type(tl.float16))
                row_mask = row_valid & valid
                for first_block in tl.range(0, k_groups, GROUPS):
                    x_off = ((first_block + group_lanes[:, None]) * 32 + lane16[None, :]) * SOURCE_FEATURE_STRIDE
                    xlo = tl.load(src + x_off).to(tl.float32)
                    xhi = tl.load(src + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
                    hi = xhi - 16.0 * xlo
                    corr = -8.0 * tl.sum(xlo + xhi, axis=1)
                    c_off = rows[:, None] * code_stride + first_block * 16 + code_lanes[None, :]
                    s_off = rows[:, None] * k_groups + first_block + group_lanes[None, :]
                    if WIDTH % TILE_N:
                        codes = tl.load(expert_codes + c_off, row_mask[:, None], other=0)
                        scale = tl.load(expert_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32) * score
                    else:
                        codes = tl.load(expert_codes + c_off)
                        scale = tl.load(expert_scales + s_off).to(tl.float32) * score
                    acc += _q4_planar_dot_step(codes, scale, xlo, hi, corr, TILE_N, GROUPS)
            tl.store(
                result + rows * RESULT_FEATURE_STRIDE,
                tl.sum(acc, axis=1),
                mask=row_valid if WIDTH % TILE_N else None,
            )
    else:
        groups = tl.arange(0, 8)
        for tile in tl.range(first_tile, tl.minimum(first_tile + TILES_PER_PROGRAM, n_tiles)):
            rows = tile * TILE_N + tl.arange(0, TILE_N)
            row_valid = rows < WIDTH
            acc = tl.zeros((TILE_N, 8), tl.float32)
            for route in tl.range(0, ROUTES):
                expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
                valid = (expert >= 0) & (expert < EXPERTS)
                tl.device_assert(valid, "Routed expert index is outside the weight bank")
                score = tl.load(scores + route * SCORES_STRIDE).to(tl.float32)
                src = source + route * SOURCE_ROUTE_STRIDE
                row_mask = row_valid & valid
                row_base = expert * WEIGHT_EXPERT_STRIDE + rows * WEIGHT_ROW_STRIDE
                for first_block in tl.range(0, k_groups, 8):
                    blocks = first_block + groups
                    active = row_mask[:, None] & (blocks[None, :] < k_groups)
                    hdr = weight + row_base[:, None] + blocks[None, :] * 18
                    scale = (tl.load(hdr, active, 0).to(tl.int16) | (tl.load(hdr + 1, active, 0).to(tl.int16) << 8)).to(
                        tl.float16, bitcast=True,
                    ).to(tl.float32) * score
                    packed = tl.load(hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0)
                    k = blocks[:, None] * 32 + lane16[None, :]
                    xlo = tl.load(src + k * SOURCE_FEATURE_STRIDE, k < K, 0.0).to(tl.float32)
                    xhi = tl.load(src + (k + 16) * SOURCE_FEATURE_STRIDE, k + 16 < K, 0.0).to(tl.float32)
                    hi = xhi - 16.0 * xlo
                    corr = -8.0 * tl.sum(xlo + xhi, axis=1)
                    high_code = (packed.to(tl.int16) >> 4).to(tl.float32)
                    products = tl.fma(packed.to(tl.float32), xlo[None, :, :], high_code * hi[None, :, :])
                    acc = tl.fma(tl.sum(products, axis=2) + corr[None, :], scale, acc)
            tl.store(result + rows * RESULT_FEATURE_STRIDE, tl.sum(acc, axis=1), row_valid)
