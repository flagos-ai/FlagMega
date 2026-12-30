# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable NHWC 2D convolution Triton kernel."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def conv2d_portable_kernel(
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
    HAS_RESIDUAL: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    M: tl.constexpr = OUT_H * OUT_W
    NT: tl.constexpr = (C_OUT + BN - 1) // BN
    pid = tl.program_id(0)
    mi = pid // NT
    ni = pid % NT
    m = mi * BM + tl.arange(0, BM)
    n = ni * BN + tl.arange(0, BN)
    y = m // OUT_W
    x = m % OUT_W
    acc = tl.zeros((BM, BN), tl.float32)
    for ky in tl.range(0, KH):
        for kx in tl.range(0, KW):
            sy = y * STRIDE_H + ky - PAD_H
            sx = x * STRIDE_W + kx - PAD_W
            valid = (m < M) & (sy >= 0) & (sy < IN_H) & (sx >= 0) & (sx < IN_W)
            tap = (ky * KW + kx) * C_IN
            for c in tl.range(0, C_IN):
                xv = tl.load(value_ptr + (sy * IN_W + sx) * C_IN + c, mask=valid, other=0.0).to(tl.float32)
                wv = tl.load(weight_ptr + (tap + c) * C_OUT + n, mask=n < C_OUT, other=0.0).to(tl.float32)
                acc += xv[:, None] * wv[None, :]
    bias = tl.load(bias_ptr + n, mask=n < C_OUT, other=0.0).to(tl.float32)
    val = (acc + bias[None, :]).to(OUT_DTYPE)
    omask = (m[:, None] < M) & (n[None, :] < C_OUT)
    off = m[:, None] * C_OUT + n[None, :]
    if HAS_RESIDUAL:
        skip = tl.load(residual_ptr + off, mask=omask, other=0.0).to(tl.float32)
        val = (val.to(tl.float32) + skip).to(OUT_DTYPE)
    tl.store(result_ptr + off, val, mask=omask)


__all__ = ["conv2d_portable_kernel"]
