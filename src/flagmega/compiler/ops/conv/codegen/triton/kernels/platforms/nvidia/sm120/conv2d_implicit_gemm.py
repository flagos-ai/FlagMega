# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 implicit-GEMM NHWC 2D convolution Triton kernel."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def conv2d_sm120_implicit_gemm_kernel(
    value_ptr,
    weight_ptr,
    bias_ptr,
    result_ptr,
    residual_ptr,
    IN_H: tl.constexpr,
    IN_W: tl.constexpr,
    OUT_H: tl.constexpr,
    OUT_W: tl.constexpr,
    C_IN: tl.constexpr,
    C_OUT: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    PAD_H: tl.constexpr,
    PAD_W: tl.constexpr,
    STRIDE_H: tl.constexpr,
    STRIDE_W: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    GROUP_M: tl.constexpr,
    WM: tl.constexpr,
    WN: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    M: tl.constexpr = OUT_H * OUT_W
    MT: tl.constexpr = (M + BM - 1) // BM
    NT: tl.constexpr = (C_OUT + BN - 1) // BN
    K: tl.constexpr = KH * KW * C_IN
    K_TILES: tl.constexpr = (K + BK - 1) // BK
    task = tl.program_id(0).to(tl.int32)
    group = task // (GROUP_M * NT)
    first_m = group * GROUP_M
    group_m = tl.minimum(MT - first_m, GROUP_M) if MT % GROUP_M else GROUP_M
    within = task % (GROUP_M * NT)
    mi = first_m + within % group_m
    ni = within // group_m
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    y = m // OUT_W
    x = m % OUT_W
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in tl.range(K_TILES, num_stages=NUM_STAGES, loop_unroll_factor=1):
        r = block * BK + k
        if KH == 1 and KW == 1 and PAD_H == 0 and PAD_W == 0 and STRIDE_H == 1 and STRIDE_W == 1:
            a = tl.load(
                value_ptr + m[:, None] * C_IN + r[None, :],
                (m[:, None] < M) & (r[None, :] < C_IN),
                0.0,
            ).to(tl.bfloat16)
        elif C_IN % BK == 0:
            c_tiles: tl.constexpr = C_IN // BK
            tap = block // c_tiles
            c = (block % c_tiles) * BK + k
            sy = y * STRIDE_H + tap // KW - PAD_H
            sx = x * STRIDE_W + tap % KW - PAD_W
            valid = (m < M) & (sy >= 0) & (sy < IN_H) & (sx >= 0) & (sx < IN_W)
            a = tl.load(
                value_ptr + ((sy * IN_W + sx) * C_IN)[:, None] + c[None, :],
                valid[:, None],
                0.0,
            ).to(tl.bfloat16)
        else:
            tap = r // C_IN
            sy = y[:, None] * STRIDE_H + tap[None, :] // KW - PAD_H
            sx = x[:, None] * STRIDE_W + tap[None, :] % KW - PAD_W
            valid = (
                (m[:, None] < M)
                & (sy >= 0)
                & (sy < IN_H)
                & (sx >= 0)
                & (sx < IN_W)
                & (r[None, :] < K)
            )
            a = tl.load(
                value_ptr + (sy * IN_W + sx) * C_IN + (r % C_IN)[None, :],
                valid,
                0.0,
            ).to(tl.bfloat16)
        b = tl.load(
            weight_ptr + r[:, None] * C_OUT + n[None, :],
            (n[None, :] < C_OUT) & (r[:, None] < K),
            0.0,
        ).to(tl.bfloat16)
        acc = tl.dot(a, b, acc)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    mo = mi * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, layout))
    no = ni * BN + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    bias = tl.load(bias_ptr + no, no < C_OUT, 0.0).to(tl.float32)
    val = acc + bias[None, :]
    off = mo[:, None] * C_OUT + no[None, :]
    omask = (mo[:, None] < M) & (no[None, :] < C_OUT)
    if HAS_RESIDUAL:
        skip = tl.load(residual_ptr + off, omask, 0.0).to(tl.float32)
        val = val.to(tl.bfloat16).to(tl.float32) + skip
    tl.store(result_ptr + off, val.to(OUT_DTYPE), omask)


__all__ = ["conv2d_sm120_implicit_gemm_kernel"]
