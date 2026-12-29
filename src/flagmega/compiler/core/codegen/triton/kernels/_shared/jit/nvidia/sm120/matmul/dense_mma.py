# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 BF16 Tensor Core MMA dense projection kernel for prefill (M >= 17)."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def dense_mma_prefill(
    X, W, Out, tokens, x_stride, w_stride, out_stride,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr,
):
    """Persistent SM120 BF16-MMA (N>=16) or vectorized FP32-FMA (N<16) matmul."""
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    if N < 16:
        tiles_m = tl.cdiv(tokens, BM)
        lanes_k = tl.arange(0, BK)
        for task in tl.range(base_tid, tiles_m * N, stride):
            pid_m = task // N
            col = task % N
            m = pid_m * BM + tl.arange(0, BM)
            m_ok = m < tokens
            acc = tl.zeros((BM, BK), tl.float32)
            for blk in tl.range(tl.cdiv(K, BK)):
                k = blk * BK + lanes_k
                k_ok = k < K
                a = tl.load(
                    X + m[:, None].to(tl.int64) * x_stride + k[None, :],
                    m_ok[:, None] & k_ok[None, :],
                    0.0,
                ).to(tl.float32)
                w = tl.load(W + col.to(tl.int64) * w_stride + k, k_ok, 0.0).to(tl.float32)
                acc = tl.fma(a, w[None, :], acc)
            res = tl.sum(acc, axis=1)
            tl.store(Out + m.to(tl.int64) * out_stride + col, res.to(OUT_DTYPE), m_ok)
        return

    tiles_m = tl.cdiv(tokens, BM)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    group_m: tl.constexpr = 4
    lanes_k = tl.arange(0, BK)
    for task in tl.range(base_tid, tiles_m * tiles_n, stride):
        group = task // (group_m * tiles_n)
        first_m = group * group_m
        group_rows = tl.minimum(tiles_m - first_m, group_m)
        in_group = task % (group_m * tiles_n)
        pid_m = first_m + in_group % group_rows
        pid_n = in_group // group_rows
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        m_ok = m < tokens
        n_ok = n < N
        acc = tl.zeros((BM, BN), tl.float32)
        for blk in tl.range(tl.cdiv(K, BK), num_stages=STAGES):
            k = blk * BK + lanes_k
            k_ok = k < K
            a = tl.load(
                X + m[:, None].to(tl.int64) * x_stride + k[None, :],
                m_ok[:, None] & k_ok[None, :],
                0.0,
            ).to(tl.bfloat16)
            b = tl.load(
                W + n[:, None].to(tl.int64) * w_stride + k[None, :],
                n_ok[:, None] & k_ok[None, :],
                0.0,
            ).to(tl.bfloat16)
            acc = tl.dot(a, tl.trans(b), acc, out_dtype=tl.float32)
        tl.store(
            Out + m[:, None].to(tl.int64) * out_stride + n[None, :],
            acc.to(OUT_DTYPE),
            m_ok[:, None] & n_ok[None, :],
        )
