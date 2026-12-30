# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 NVFP4-5D sibling QKV projections with optional bias, RoPE, and FP8 outputs."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    nvfp4_alpha,
    nvfp4_apply_deferred_layernorm,
    nvfp4_load_a_5d,
    nvfp4_load_b_5d,
    nvfp4_prefetch_b_5d,
    nvfp4_tile_coordinates,
)


@triton.jit
def _qkv_output_pointers(
    part, OUT0, OUT1, OUT2, FP8_0, FP8_1, FP8_2,
    M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr, N2: tl.constexpr,
):
    bf16 = OUT0 if M0 != 1 else OUT1 if M1 != 1 else OUT2
    fp8 = FP8_0 if M0 else FP8_1 if M1 else FP8_2
    out0 = OUT0 if M0 != 1 else bf16
    out1 = OUT1 if M1 != 1 else bf16
    out2 = OUT2 if M2 != 1 else bf16
    f0 = FP8_0 if M0 else fp8
    f1 = FP8_1 if M1 else fp8
    f2 = FP8_2 if M2 else fp8
    out = (
        tl.where(part == 0, out0, out1)
        if N2 == 0
        else tl.where(part == 0, out0, tl.where(part == 1, out1, out2))
    )
    out_fp8 = (
        tl.where(part == 0, f0, f1)
        if N2 == 0
        else tl.where(part == 0, f0, tl.where(part == 1, f1, f2))
    )
    return out, out_fp8


@triton.jit
def _qkv_store(
    OUTPUT, FP8, offset, value, mask, part,
    M0: tl.constexpr, M1: tl.constexpr, M2: tl.constexpr,
):
    if M0 or M1 or M2:
        fp8_split = ((part == 0) & (M0 != 0)) | ((part == 1) & (M1 != 0)) | ((part == 2) & (M2 != 0))
        if (M0 and M1 and M2) or fp8_split:
            tl.store(FP8 + offset, value.to(tl.float8e4nv), mask)
    if M0 != 1 or M1 != 1 or M2 != 1:
        bf16_split = ((part == 0) & (M0 != 1)) | ((part == 1) & (M1 != 1)) | ((part == 2) & (M2 != 1))
        if (M0 != 1 and M1 != 1 and M2 != 1) or bf16_split:
            tl.store(OUTPUT + offset, value.to(tl.bfloat16), mask)


@triton.jit
def _store_rope_part(
    OUT, FP8, rows, cols, lo, hi, M: tl.constexpr, WIDTH: tl.constexpr,
    HALF_HEAD: tl.constexpr, MODE: tl.constexpr,
):
    offset = rows[:, None] * WIDTH + cols[None, :]
    mask_lo = (rows[:, None] < M) & (cols[None, :] >= 0) & (cols[None, :] < WIDTH)
    mask_hi = (rows[:, None] < M) & (cols[None, :] + HALF_HEAD >= 0) & (cols[None, :] + HALF_HEAD < WIDTH)
    if MODE != 1:
        tl.store(OUT + offset, lo.to(tl.bfloat16), mask_lo)
        tl.store(OUT + offset + HALF_HEAD, hi.to(tl.bfloat16), mask_hi)
    if MODE:
        tl.store(FP8 + offset, lo.to(tl.float8e4nv), mask_lo)
        tl.store(FP8 + offset + HALF_HEAD, hi.to(tl.float8e4nv), mask_hi)


@triton.jit
def _qkv_5d_tile(
    A, AS, B, BS, OUTPUT, BIAS, ROPE, alpha, rotate, start, width, row, col,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr,
    S_ROWS_A: tl.constexpr, S_ROWS_B: tl.constexpr, EVICT: tl.constexpr,
    EVEN_M: tl.constexpr, HEAD_DIM: tl.constexpr, FP8=None, part=None,
    M0: tl.constexpr = 0, M1: tl.constexpr = 0, M2: tl.constexpr = 0,
    OUT0=None, OUT1=None, OUT2=None, FP8_0=None, FP8_1=None, FP8_2=None,
    N0: tl.constexpr = 0, N1: tl.constexpr = 0, N2: tl.constexpr = 0,
    norm_in=None, NORM_TILES: tl.constexpr = 0, NORM_EPSILON: tl.constexpr = 0.0,
):
    HALF_HEAD: tl.constexpr = HEAD_DIM // 2
    acc = tl.zeros((BM, BN), tl.float32)
    for i in tl.range(0, tl.cdiv(K, BK), num_stages=STAGES):
        a, sa = nvfp4_load_a_5d(A, AS, row, i, M, K, BM, BK, S_ROWS_A, EVEN_M)
        b, sb = nvfp4_load_b_5d(B, BS, col, i, N, K, BN, BK, S_ROWS_B, False, EVICT)
        acc = tl.dot_scaled(a, sa, "e2m1", b, sb, "e2m1", acc)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    mr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma))
    nc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
    value = acc * alpha
    norm_stats, norm_gamma, norm_shift = norm_in
    if norm_stats is not None:
        value = nvfp4_apply_deferred_layernorm(
            value, norm_stats, norm_gamma, norm_shift, row, col + nc,
            M, N, K, BM, mma, NORM_TILES, NORM_EPSILON,
        )
    if ROPE is not None:
        shared = tle.gpu.alloc((BM, BN), tl.float32, nv_mma_shared_layout=False)
        tl.store(tle.gpu.local_ptr(shared, (mr[:, None], nc[None, :]), shape=(BM, BN)), value)
        tl.debug_barrier()
        warps: tl.constexpr = WM * WN
        layout: tl.constexpr = tle.gpu.BlockEncoding([1, 16], [4, 8], [warps, 1], [1, 0])
        lr = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
        lc = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
        staged = tl.load(tle.gpu.local_ptr(shared, (lr[:, None], lc[None, :]), shape=(BM, BN)))
        lo, hi = tl.split(staged.reshape(BM, BN // 2, 2))
        pair_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [4, 8], [warps, 1], [1, 0])
        m = row + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, pair_layout))
        lane = tle.gpu.set_layout(tl.arange(0, BN // 2), tle.gpu.SlicedEncoding(0, pair_layout))
        pn = col // BN
        tiles_per_head: tl.constexpr = HEAD_DIM // BN
        half_off = (pn % tiles_per_head) * (BN // 2)
        dim = half_off + lane
        head_col = pn // tiles_per_head * HEAD_DIM
        if BIAS is not None:
            lo += tl.load(BIAS + head_col + dim).to(tl.float32)[None, :]
            hi += tl.load(BIAS + head_col + dim + HALF_HEAD).to(tl.float32)[None, :]
        if rotate:
            offset = m[:, None] * HEAD_DIM + dim[None, :]
            cos = tl.load(ROPE + offset, m[:, None] < M, 0.0)
            sin = tl.load(ROPE + offset + HALF_HEAD, m[:, None] < M, 0.0)
            real = lo * cos - hi * sin
            hi = hi * cos + lo * sin
            lo = real
        if part == 0:
            _store_rope_part(OUT0, FP8_0, m, head_col + dim, lo, hi, M, N0, HALF_HEAD, M0)
        elif part == 1:
            _store_rope_part(OUT1, FP8_1, m, head_col + dim - N0, lo, hi, M, N1, HALF_HEAD, M1)
        elif N2:
            _store_rope_part(OUT2, FP8_2, m, head_col + dim - N0 - N1, lo, hi, M, N2, HALF_HEAD, M2)
    else:
        if BIAS is not None:
            value += tl.load(BIAS + col + nc).to(tl.float32)[None, :]
        if M0 == 1 and M1 == 1 and M2 == 1:
            shared = tle.gpu.alloc((BM, BN), tl.float8e4nv, nv_mma_shared_layout=False)
            ptr = tle.gpu.local_ptr(shared, (mr[:, None], nc[None, :]), shape=(BM, BN))
            tl.store(ptr, value.to(tl.float8e4nv))
            tl.debug_barrier()
            block: tl.constexpr = tle.gpu.BlockEncoding([1, 16], [4, 8], [4, 1], [1, 0])
            r = tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, block))
            c = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, block))
            staged = tl.load(tle.gpu.local_ptr(shared, (r[:, None], c[None, :]), shape=(BM, BN)))
            m = row + r
            offset = m[:, None] * width + (col - start + c[None, :])
            tl.store(FP8 + offset, staged, m[:, None] < M)
        else:
            m = row + mr
            offset = m[:, None] * width + (col - start + nc[None, :])
            _qkv_store(OUTPUT, FP8, offset, value, m[:, None] < M, part, M0, M1, M2)


@triton.jit
def nvfp4_qkv_5d(
    A, AS, AG, B, BS, BG, OUT0, OUT1, OUT2,
    M: tl.constexpr, N0: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
    K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    WM: tl.constexpr, WN: tl.constexpr, STAGES: tl.constexpr, GROUP_M: tl.constexpr,
    MULTIPLIER: tl.constexpr, HEAD_DIM: tl.constexpr = 256, TASK=None,
    BIAS=None, ROPE=None, R0: tl.constexpr = False, R1: tl.constexpr = False, R2: tl.constexpr = False,
    S_ROWS_A: tl.constexpr = 0, S_ROWS_B: tl.constexpr = 128,
    TAIL32: tl.constexpr = False, EVICT: tl.constexpr = "",
    FP8_0=None, FP8_1=None, FP8_2=None,
    M0: tl.constexpr = 0, M1: tl.constexpr = 0, M2: tl.constexpr = 0,
    PDL: tl.constexpr = False, TAIL16: tl.constexpr = False,
    NORM_IN=None, NORM_GAMMA=None, NORM_SHIFT=None,
    NORM_TILES: tl.constexpr = 0, NORM_EPSILON: tl.constexpr = 0.0,
):
    """5D-scale fused sibling NVFP4 QKV projection with optional interleaved RoPE and FP8 outputs."""
    tail_m: tl.constexpr = 16 if TAIL16 else 32
    pid = tl.program_id(0) if TASK is None else TASK
    tiles_m: tl.constexpr = triton.cdiv(M, BM)
    pm, pn = nvfp4_tile_coordinates(pid, tiles_m, (N0 + N1 + N2) // BN, GROUP_M)
    col = pn * BN
    part = (col >= N0).to(tl.int32) + (col >= N0 + N1).to(tl.int32)
    alpha = nvfp4_alpha(tl.load(AG), tl.load(BG + part), MULTIPLIER)
    start = tl.where(part == 0, 0, tl.where(part == 1, N0, N0 + N1))
    width = tl.where(part == 0, N0, tl.where(part == 1, N1, N2))
    if ROPE is not None:
        output, fp8 = None, None
    elif M0 or M1 or M2:
        output, fp8 = _qkv_output_pointers(part, OUT0, OUT1, OUT2, FP8_0, FP8_1, FP8_2, M0, M1, M2, N2)
    else:
        output = (
            tl.where(part == 0, OUT0, OUT1)
            if N2 == 0
            else tl.where(part == 0, OUT0, tl.where(part == 1, OUT1, OUT2))
        )
        fp8 = None
    rotate = ((part == 0) & R0) | ((part == 1) & R1) | ((part == 2) & R2)
    if PDL:
        nvfp4_prefetch_b_5d(B, BS, col, 0, tl.cdiv(K, BK), N0 + N1 + N2, K, BN, BK, S_ROWS_B)
        if ROPE is not None:
            r = pm * BM + tl.arange(0, BM)
            pdl.prefetch_immutable(ROPE + r * HEAD_DIM, rotate & (r < M))
        pdl.wait()
    if (TAIL32 or TAIL16) and M % BM != 0 and tail_m >= M % BM:
        if pm == tiles_m - 1:
            _qkv_5d_tile(
                A, AS, B, BS, output, BIAS, ROPE, alpha, rotate, start, width, pm * BM, col,
                M, N0 + N1 + N2, K, tail_m, BN, BK, 1, WM * WN, 2, S_ROWS_A, S_ROWS_B, EVICT, False,
                HEAD_DIM, fp8, part, M0, M1, M2, OUT0, OUT1, OUT2, FP8_0, FP8_1, FP8_2, N0, N1, N2,
                (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
            )
        else:
            _qkv_5d_tile(
                A, AS, B, BS, output, BIAS, ROPE, alpha, rotate, start, width, pm * BM, col,
                M, N0 + N1 + N2, K, BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, True,
                HEAD_DIM, fp8, part, M0, M1, M2, OUT0, OUT1, OUT2, FP8_0, FP8_1, FP8_2, N0, N1, N2,
                (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
            )
    else:
        _qkv_5d_tile(
            A, AS, B, BS, output, BIAS, ROPE, alpha, rotate, start, width, pm * BM, col,
            M, N0 + N1 + N2, K, BM, BN, BK, WM, WN, STAGES, S_ROWS_A, S_ROWS_B, EVICT, M % BM == 0,
            HEAD_DIM, fp8, part, M0, M1, M2, OUT0, OUT1, OUT2, FP8_0, FP8_1, FP8_2, N0, N1, N2,
            (NORM_IN, NORM_GAMMA, NORM_SHIFT), NORM_TILES, NORM_EPSILON,
        )
