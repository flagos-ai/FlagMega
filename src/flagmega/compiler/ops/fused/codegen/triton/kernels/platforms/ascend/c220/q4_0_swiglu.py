# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend C220 fused Q4_0 SwiGLU kernels (shared FP8 prep + FP16-code split-K)."""

import triton
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.ascend.c220.q4_planar_gemv import (
    _load_planar_q4_activation,
    _slice_planar_2d,
    _tiled_planar_q4_0_tile,
    inline_f16_q4_0_gemv,
    prepare_q4_fp8_strided,
)


@triton.jit
def q4_0_swiglu_prepare(source, prepared, K: tl.constexpr, GROUP_TILE: tl.constexpr = 1,
                        SINGLE_WAVE: tl.constexpr = False):
    prepare_q4_fp8_strided(source, prepared, K, GROUP_TILE, SINGLE_WAVE)


@triton.jit
def q4_0_swiglu_f16_split_k(
    prepared, gate_weight, up_weight, partials,
    K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr, SPLITS: tl.constexpr,
    GROUP_TILE: tl.constexpr = 1, STAGES: tl.constexpr = 1,
):
    tiles: tl.constexpr = N // TILE_N
    half_tasks: tl.constexpr = tiles * SPLITS
    pid = tl.program_id(0)
    sibling = pid // half_tasks
    local_task = pid % half_tasks
    dst = partials + sibling * (SPLITS * N)
    if sibling == 0:
        inline_f16_q4_0_gemv(prepared, gate_weight, dst, local_task, K, N, TILE_N, SPLITS, GROUP_TILE, STAGES)
    else:
        inline_f16_q4_0_gemv(prepared, up_weight, dst, local_task, K, N, TILE_N, SPLITS, GROUP_TILE, STAGES)


@triton.jit
def q4_0_swiglu_finalize(partials, result, N: tl.constexpr, TILE_N: tl.constexpr, SPLITS: tl.constexpr):
    tile = tl.program_id(0)
    cols = tl.arange(0, TILE_N)
    split = tl.arange(0, triton.next_power_of_2(SPLITS))
    mask = split[:, None] < SPLITS
    base = (tile * SPLITS + split[:, None]) * TILE_N + cols[None, :]
    gate = tl.sum(tl.load(partials + base, mask, 0.0), axis=0)
    up = tl.sum(tl.load(partials + SPLITS * N + base, mask, 0.0), axis=0)
    tl.store(result + tile * TILE_N + cols, (gate * tl.sigmoid(gate)) * up)


@triton.jit
def q4_0_swiglu_planar(
    prepared, gate_weight, up_weight, result,
    K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr,
    PLANAR_KMAJOR: tl.constexpr = False, FP16_CODES: tl.constexpr = False,
):
    pid = tl.program_id(0)
    stride = tl.num_programs(0)
    if PLANAR_KMAJOR:
        x_lo, x_hi_delta, bias = _load_planar_q4_activation(prepared, K, False, FP16_CODES)
        tiles: tl.constexpr = N // TILE_N
        cols = tl.arange(0, TILE_N)
        for tile in tl.range(pid, tiles, stride):
            g = _tiled_planar_q4_0_tile(gate_weight, x_lo, x_hi_delta, bias, tile, 0,
                                        K, N, TILE_N, TILE_K, TILE_N, 1 if FP16_CODES else 2, FP16_CODES)
            u = _tiled_planar_q4_0_tile(up_weight, x_lo, x_hi_delta, bias, tile, 0,
                                        K, N, TILE_N, TILE_K, TILE_N, 1 if FP16_CODES else 2, FP16_CODES)
            tl.store(result + tile * TILE_N + cols, (g * tl.sigmoid(g)) * u)
    else:
        # Raw Q4_0 fallback when weights are not constant/repacked.
        k_groups: tl.constexpr = K // 32
        row_bytes: tl.constexpr = k_groups * 18
        lane16 = tl.arange(0, 16)
        lane2 = tl.arange(0, 2)
        SUB_N: tl.constexpr = min(TILE_N, 8)
        GROUPS: tl.constexpr = min(k_groups & -k_groups, 8)
        groups = tl.arange(0, GROUPS)
        x_lo, x_hi, _ = _load_planar_q4_activation(prepared, K, False, False)
        for tile in tl.range(pid, triton.cdiv(N, TILE_N), stride):
            for sub in tl.range(0, TILE_N, SUB_N):
                rows = tile * TILE_N + sub + tl.arange(0, SUB_N)
                row_mask = rows < N
                acc_g = tl.zeros((SUB_N, GROUPS), tl.float32)
                acc_u = tl.zeros((SUB_N, GROUPS), tl.float32)
                for first_block in tl.range(0, k_groups, GROUPS):
                    blocks = first_block + groups
                    active = row_mask[:, None] & (blocks[None, :] < k_groups)
                    lo = _slice_planar_2d(x_lo, first_block, GROUPS, 16)
                    hi = _slice_planar_2d(x_hi, first_block, GROUPS, 16)
                    g_hdr = gate_weight + rows[:, None] * row_bytes + blocks[None, :] * 18
                    g_sb = tl.load(g_hdr[:, :, None] + lane2[None, None, :], active[:, :, None], 0).to(tl.int16)
                    g_s = (
                        tl.sum(g_sb << (lane2[None, None, :] * 8), axis=2)
                        .to(tl.int16)
                        .to(tl.float16, bitcast=True)
                        .to(tl.float32)
                    )
                    g_ci = tl.load(g_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0).to(tl.int16)
                    g_dot = tl.sum(
                        tl.fma(
                            ((g_ci >> 4) - 8).to(tl.float32),
                            hi[None, :, :],
                            ((g_ci & 15) - 8).to(tl.float32) * lo[None, :, :],
                        ),
                        axis=2,
                    )
                    acc_g = tl.fma(g_dot, g_s, acc_g)
                    u_hdr = up_weight + rows[:, None] * row_bytes + blocks[None, :] * 18
                    u_sb = tl.load(u_hdr[:, :, None] + lane2[None, None, :], active[:, :, None], 0).to(tl.int16)
                    u_s = (
                        tl.sum(u_sb << (lane2[None, None, :] * 8), axis=2)
                        .to(tl.int16)
                        .to(tl.float16, bitcast=True)
                        .to(tl.float32)
                    )
                    u_ci = tl.load(u_hdr[:, :, None] + 2 + lane16[None, None, :], active[:, :, None], 0).to(tl.int16)
                    u_dot = tl.sum(
                        tl.fma(
                            ((u_ci >> 4) - 8).to(tl.float32),
                            hi[None, :, :],
                            ((u_ci & 15) - 8).to(tl.float32) * lo[None, :, :],
                        ),
                        axis=2,
                    )
                    acc_u = tl.fma(u_dot, u_s, acc_u)
                g_val = tl.sum(acc_g, axis=1)
                u_val = tl.sum(acc_u, axis=1)
                tl.store(result + rows, (g_val * tl.sigmoid(g_val)) * u_val, row_mask)
