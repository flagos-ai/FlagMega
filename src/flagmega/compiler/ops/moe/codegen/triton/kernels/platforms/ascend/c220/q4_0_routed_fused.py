# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend vector-core fused Q4_0 routed expert gate/up and down/combine kernels."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.extensions import extract_slice
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.ascend.c220.q4_0_grouped import (
    _slice_grouped_1d,
    _slice_grouped_2d,
)

_HAS_EXTRACT_SLICE = tl.constexpr(extract_slice is not None)


@triton.jit
def _slice_route_2d(table, route, BLOCKS: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (route, 0, 0), (1, BLOCKS, 16), (1, 1, 1)).reshape((BLOCKS, 16))
    r_idx = tl.full((1, BLOCKS, 16), route, tl.int32)
    return tl.gather(table, r_idx, 0).reshape((BLOCKS, 16))


@triton.jit
def _slice_route_1d(table, route, BLOCKS: tl.constexpr):
    if _HAS_EXTRACT_SLICE:
        return extract_slice(table, (route, 0), (1, BLOCKS), (1, 1)).reshape((BLOCKS,))
    r_idx = tl.full((1, BLOCKS), route, tl.int32)
    return tl.gather(table, r_idx, 0).reshape((BLOCKS,))


@triton.jit
def _kmajor_q4_dot_step(bank, tile, start, lo, hi, corr, score,
                        WIDTH: tl.constexpr, K: tl.constexpr, TILE_N: tl.constexpr, GROUPS: tl.constexpr):
    block = tile * (K // 32) + start
    cols = tl.arange(0, TILE_N)
    code_lanes = tl.arange(0, GROUPS * 16)
    group_lanes = tl.arange(0, GROUPS)
    codes = tl.load(bank + block * (16 * TILE_N) + code_lanes[:, None] * TILE_N + cols[None, :])
    scales = (bank + WIDTH * (K // 2)).to(tl.pointer_type(tl.float16))
    scale = tl.load(scales + block * TILE_N + group_lanes[:, None] * TILE_N + cols[None, :])
    packed = codes.to(tl.float16).to(tl.float32).reshape((GROUPS, 16, TILE_N))
    high = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((GROUPS, 16, TILE_N))
    products = tl.fma(packed, lo[:, :, None], high * hi[:, :, None])
    return (tl.sum(products, axis=1) + corr[:, None]) * (scale.to(tl.float32) * score)


@triton.jit
def _matrix_q4_dot_step(codes, scale, lo, hi, corr, TILE_N: tl.constexpr, GROUPS: tl.constexpr):
    packed = codes.to(tl.float16).to(tl.float32).reshape((TILE_N, GROUPS, 16))
    high_code = (codes.to(tl.int16) >> 4).to(tl.float16).to(tl.float32).reshape((TILE_N, GROUPS, 16))
    products = tl.fma(packed, lo[None, :, :], high_code * hi[None, :, :])
    return (tl.sum(products, axis=2) + corr[None, :]) * scale


@triton.jit
def routed_q4_0_gate_up_planar(
    source, gate, up, ids, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    GATE_EXPERT_STRIDE: tl.constexpr, GATE_ROW_STRIDE: tl.constexpr,
    UP_EXPERT_STRIDE: tl.constexpr, UP_ROW_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr, RESULT_ROUTE_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    PLANAR: tl.constexpr = False, PLANAR_KMAJOR: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    ROUTES: tl.constexpr = 8
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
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

    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    if PLANAR_KMAJOR:
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 4)
        cols = tl.arange(0, TILE_N)
        for task in tl.range(pid, ROUTES * n_tiles, num_progs):
            route = task % ROUTES
            tile_idx = task // ROUTES
            expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Routed expert index is outside the weight bank")
            gate_bank = gate + expert * GATE_EXPERT_STRIDE
            up_bank = up + expert * UP_EXPERT_STRIDE
            acc_g = tl.zeros((GROUPS, TILE_N), tl.float32)
            acc_u = tl.zeros((GROUPS, TILE_N), tl.float32)
            for first_block in tl.range(0, k_groups, GROUPS, num_stages=2):
                lo = _slice_grouped_2d(hoist_lo, first_block, GROUPS)
                hi = _slice_grouped_2d(hoist_delta, first_block, GROUPS)
                corr = _slice_grouped_1d(hoist_bias, first_block, GROUPS)
                acc_g += _kmajor_q4_dot_step(gate_bank, tile_idx, first_block, lo, hi, corr, 1.0,
                                             WIDTH, K, TILE_N, GROUPS)
                acc_u += _kmajor_q4_dot_step(up_bank, tile_idx, first_block, lo, hi, corr, 1.0,
                                             WIDTH, K, TILE_N, GROUPS)
            g_val = tl.sum(acc_g, axis=0)
            u_val = tl.sum(acc_u, axis=0)
            out = (g_val * tl.sigmoid(g_val)) * u_val
            dst = result + route * RESULT_ROUTE_STRIDE + (tile_idx * TILE_N + cols) * RESULT_FEATURE_STRIDE
            tl.store(dst, out)
    elif PLANAR:
        SUB_N: tl.constexpr = min(TILE_N, 8)
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 16)
        code_stride: tl.constexpr = K // 2
        scale_offset: tl.constexpr = WIDTH * code_stride
        code_lanes = tl.arange(0, GROUPS * 16)
        group_lanes = tl.arange(0, GROUPS)
        for task in tl.range(pid, ROUTES * n_tiles, num_progs):
            route = task // n_tiles
            expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Routed expert index is outside the weight bank")
            gate_codes = gate + expert * GATE_EXPERT_STRIDE
            gate_scales = (gate_codes + scale_offset).to(tl.pointer_type(tl.float16))
            up_codes = up + expert * UP_EXPERT_STRIDE
            up_scales = (up_codes + scale_offset).to(tl.pointer_type(tl.float16))
            tile_row_start = (task % n_tiles) * TILE_N
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_row_start + sub + tl.arange(0, SUB_N)
                row_mask = (rows < WIDTH) & valid
                acc_g = tl.zeros((SUB_N, GROUPS), tl.float32)
                acc_u = tl.zeros((SUB_N, GROUPS), tl.float32)
                for first_block in tl.range(0, k_groups, GROUPS, num_stages=2):
                    lo = _slice_grouped_2d(hoist_lo, first_block, GROUPS)
                    hi = _slice_grouped_2d(hoist_delta, first_block, GROUPS)
                    corr = _slice_grouped_1d(hoist_bias, first_block, GROUPS)
                    c_off = rows[:, None] * code_stride + first_block * 16 + code_lanes[None, :]
                    s_off = rows[:, None] * k_groups + first_block + group_lanes[None, :]
                    g_c = tl.load(gate_codes + c_off, row_mask[:, None], other=0)
                    g_s = tl.load(gate_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32)
                    acc_g += _matrix_q4_dot_step(g_c, g_s, lo, hi, corr, SUB_N, GROUPS)
                    u_c = tl.load(up_codes + c_off, row_mask[:, None], other=0)
                    u_s = tl.load(up_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32)
                    acc_u += _matrix_q4_dot_step(u_c, u_s, lo, hi, corr, SUB_N, GROUPS)
                g_val = tl.sum(acc_g, axis=1)
                u_val = tl.sum(acc_u, axis=1)
                out = (g_val * tl.sigmoid(g_val)) * u_val
                dst = result + route * RESULT_ROUTE_STRIDE + rows * RESULT_FEATURE_STRIDE
                tl.store(dst, out, rows < WIDTH)
    else:
        SUB_N: tl.constexpr = min(TILE_N, 8)
        groups = tl.arange(0, 8)
        for task in tl.range(pid, ROUTES * n_tiles, num_progs):
            route = task // n_tiles
            expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
            valid = (expert >= 0) & (expert < EXPERTS)
            tl.device_assert(valid, "Routed expert index is outside the weight bank")
            tile_row_start = (task % n_tiles) * TILE_N
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_row_start + sub + tl.arange(0, SUB_N)
                row_mask = (rows < WIDTH) & valid
                g_base = expert * GATE_EXPERT_STRIDE + rows * GATE_ROW_STRIDE
                u_base = expert * UP_EXPERT_STRIDE + rows * UP_ROW_STRIDE
                acc_g = tl.zeros((SUB_N, 8), tl.float32)
                acc_u = tl.zeros((SUB_N, 8), tl.float32)
                for first_block in tl.range(0, k_groups, 8):
                    blocks = first_block + groups
                    active = row_mask[:, None] & (blocks[None, :] < k_groups)
                    lo = _slice_grouped_2d(hoist_lo, first_block, 8)
                    hi = _slice_grouped_2d(hoist_delta, first_block, 8)
                    corr = _slice_grouped_1d(hoist_bias, first_block, 8)
                    g_hdr = gate + g_base[:, None] + blocks[None, :] * 18
                    g_s = (
                        tl.load(g_hdr, active, 0).to(tl.int16) | (tl.load(g_hdr + 1, active, 0).to(tl.int16) << 8)
                    ).to(tl.float16, bitcast=True).to(tl.float32)
                    g_p = tl.load(g_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0)
                    g_h = (g_p.to(tl.int16) >> 4).to(tl.float32)
                    g_dot = tl.sum(tl.fma(g_p.to(tl.float32), lo[None, :, :], g_h * hi[None, :, :]), axis=2)
                    acc_g = tl.fma(g_dot + corr[None, :], g_s, acc_g)
                    u_hdr = up + u_base[:, None] + blocks[None, :] * 18
                    u_s = (
                        tl.load(u_hdr, active, 0).to(tl.int16) | (tl.load(u_hdr + 1, active, 0).to(tl.int16) << 8)
                    ).to(tl.float16, bitcast=True).to(tl.float32)
                    u_p = tl.load(u_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0)
                    u_h = (u_p.to(tl.int16) >> 4).to(tl.float32)
                    u_dot = tl.sum(tl.fma(u_p.to(tl.float32), lo[None, :, :], u_h * hi[None, :, :]), axis=2)
                    acc_u = tl.fma(u_dot + corr[None, :], u_s, acc_u)
                g_val = tl.sum(acc_g, axis=1)
                u_val = tl.sum(acc_u, axis=1)
                out = (g_val * tl.sigmoid(g_val)) * u_val
                dst = result + route * RESULT_ROUTE_STRIDE + rows * RESULT_FEATURE_STRIDE
                tl.store(dst, out, rows < WIDTH)


@triton.jit
def routed_q4_0_down_planar(
    source, weight, ids, scores, result,
    EXPERTS: tl.constexpr, WIDTH: tl.constexpr, K: tl.constexpr,
    TILE_N: tl.constexpr,
    SOURCE_ROUTE_STRIDE: tl.constexpr, SOURCE_FEATURE_STRIDE: tl.constexpr,
    WEIGHT_EXPERT_STRIDE: tl.constexpr, WEIGHT_ROW_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr, SCORES_STRIDE: tl.constexpr, RESULT_FEATURE_STRIDE: tl.constexpr,
    PLANAR: tl.constexpr = False, PLANAR_KMAJOR: tl.constexpr = False,
):
    tl.static_assert(K % 32 == 0)
    ROUTES: tl.constexpr = 8
    n_tiles: tl.constexpr = triton.cdiv(WIDTH, TILE_N)
    k_groups: tl.constexpr = K // 32
    lane16 = tl.arange(0, 16)
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    if PLANAR_KMAJOR:
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 4)
        padded_k: tl.constexpr = triton.next_power_of_2(k_groups)
        HOIST_ROUTES: tl.constexpr = padded_k <= 16
        cols = tl.arange(0, TILE_N)
        if HOIST_ROUTES:
            r_idx = tl.arange(0, ROUTES)
            b_idx = tl.arange(0, padded_k)
            x_off = r_idx[:, None, None] * SOURCE_ROUTE_STRIDE + (
                b_idx[None, :, None] * 32 + lane16[None, None, :]
            ) * SOURCE_FEATURE_STRIDE
            if k_groups == padded_k:
                all_lo = tl.load(source + x_off).to(tl.float32)
                all_hi = tl.load(source + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
            else:
                x_mask = b_idx[None, :, None] < k_groups
                all_lo = tl.load(source + x_off, x_mask, 0.0).to(tl.float32)
                all_hi = tl.load(source + x_off + 16 * SOURCE_FEATURE_STRIDE, x_mask, 0.0).to(tl.float32)
            all_delta = all_hi - 16.0 * all_lo
            all_bias = -8.0 * tl.sum(all_lo + all_hi, axis=2)
        group_lanes = tl.arange(0, GROUPS)
        for tile_idx in tl.range(pid, n_tiles, num_progs):
            acc = tl.zeros((GROUPS, TILE_N), tl.float32)
            for route in tl.range(0, ROUTES):
                expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
                valid = (expert >= 0) & (expert < EXPERTS)
                tl.device_assert(valid, "Routed expert index is outside the weight bank")
                score = tl.load(scores + route * SCORES_STRIDE).to(tl.float32)
                expert_bank = weight + expert * WEIGHT_EXPERT_STRIDE
                if HOIST_ROUTES:
                    r_lo = _slice_route_2d(all_lo, route, padded_k)
                    r_delta = _slice_route_2d(all_delta, route, padded_k)
                    r_bias = _slice_route_1d(all_bias, route, padded_k)
                    for first_block in tl.range(0, k_groups, GROUPS, num_stages=2):
                        lo = _slice_grouped_2d(r_lo, first_block, GROUPS)
                        hi = _slice_grouped_2d(r_delta, first_block, GROUPS)
                        corr = _slice_grouped_1d(r_bias, first_block, GROUPS)
                        acc += _kmajor_q4_dot_step(expert_bank, tile_idx, first_block, lo, hi, corr, score,
                                                   WIDTH, K, TILE_N, GROUPS)
                else:
                    src = source + route * SOURCE_ROUTE_STRIDE
                    for first_block in tl.range(0, k_groups, GROUPS, num_stages=2):
                        x_off = ((first_block + group_lanes[:, None]) * 32 + lane16[None, :]) * SOURCE_FEATURE_STRIDE
                        xlo = tl.load(src + x_off).to(tl.float32)
                        xhi = tl.load(src + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
                        hi = xhi - 16.0 * xlo
                        corr = -8.0 * tl.sum(xlo + xhi, axis=1)
                        acc += _kmajor_q4_dot_step(expert_bank, tile_idx, first_block, xlo, hi, corr, score,
                                                   WIDTH, K, TILE_N, GROUPS)
            tl.store(result + (tile_idx * TILE_N + cols) * RESULT_FEATURE_STRIDE, tl.sum(acc, axis=0))
    elif PLANAR:
        SUB_N: tl.constexpr = min(TILE_N, 16)
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 16)
        code_stride: tl.constexpr = K // 2
        scale_offset: tl.constexpr = WIDTH * code_stride
        code_lanes = tl.arange(0, GROUPS * 16)
        group_lanes = tl.arange(0, GROUPS)
        for tile_idx in tl.range(pid, n_tiles, num_progs):
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_idx * TILE_N + sub + tl.arange(0, SUB_N)
                row_valid = rows < WIDTH
                acc = tl.zeros((SUB_N, GROUPS), tl.float32)
                for route in tl.range(0, ROUTES):
                    expert = tl.load(ids + route * IDS_STRIDE).to(tl.int64)
                    valid = (expert >= 0) & (expert < EXPERTS)
                    tl.device_assert(valid, "Routed expert index is outside the weight bank")
                    score = tl.load(scores + route * SCORES_STRIDE).to(tl.float32)
                    src = source + route * SOURCE_ROUTE_STRIDE
                    expert_codes = weight + expert * WEIGHT_EXPERT_STRIDE
                    expert_scales = (expert_codes + scale_offset).to(tl.pointer_type(tl.float16))
                    row_mask = row_valid & valid
                    for first_block in tl.range(0, k_groups, GROUPS, num_stages=2):
                        x_off = ((first_block + group_lanes[:, None]) * 32 + lane16[None, :]) * SOURCE_FEATURE_STRIDE
                        xlo = tl.load(src + x_off).to(tl.float32)
                        xhi = tl.load(src + x_off + 16 * SOURCE_FEATURE_STRIDE).to(tl.float32)
                        hi = xhi - 16.0 * xlo
                        corr = -8.0 * tl.sum(xlo + xhi, axis=1)
                        c_off = rows[:, None] * code_stride + first_block * 16 + code_lanes[None, :]
                        s_off = rows[:, None] * k_groups + first_block + group_lanes[None, :]
                        codes = tl.load(expert_codes + c_off, row_mask[:, None], other=0)
                        scale = tl.load(expert_scales + s_off, row_mask[:, None], other=0.0).to(tl.float32) * score
                        acc += _matrix_q4_dot_step(codes, scale, xlo, hi, corr, SUB_N, GROUPS)
                tl.store(result + rows * RESULT_FEATURE_STRIDE, tl.sum(acc, axis=1), row_valid)
    else:
        SUB_N: tl.constexpr = min(TILE_N, 16)
        groups = tl.arange(0, 8)
        for tile_idx in tl.range(pid, n_tiles, num_progs):
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile_idx * TILE_N + sub + tl.arange(0, SUB_N)
                row_valid = rows < WIDTH
                acc = tl.zeros((SUB_N, 8), tl.float32)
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
                        scale = (
                            tl.load(hdr, active, 0).to(tl.int16) | (tl.load(hdr + 1, active, 0).to(tl.int16) << 8)
                        ).to(tl.float16, bitcast=True).to(tl.float32) * score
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
