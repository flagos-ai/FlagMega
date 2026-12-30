# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 3D-batched group-32 INT8 (q8_0) Tensor Core GEMM for small blocks (M <= 8)."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def q8_tc_m8(
    X, W, WS, Y, tokens, x_stride, out_stride,
    N: tl.constexpr, K: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr,
):
    """Exact group-32 INT8xBF16 3D-batched Tensor Core dot with post-dot scale FMA."""
    base = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    split: tl.constexpr = BK // 32
    m = tl.arange(0, 8)
    m_ok = m < tokens
    k32 = tl.arange(0, 32)
    s = tl.arange(0, split)
    for pn in tl.range(base, tiles_n, stride):
        n = pn * BN + tl.arange(0, BN)
        n_ok = n < N
        acc = tl.zeros((split, BN, 8), tl.float32)
        for blk in tl.range(0, K // BK, num_stages=STAGES):
            grp = blk * split + s
            col = grp[:, None] * 32 + k32[None, :]
            w = tl.load(
                W + n[None, :, None].to(tl.int64) * K + col[:, None, :],
                n_ok[None, :, None], 0, eviction_policy="evict_first",
            ).to(tl.int8, bitcast=True).to(tl.bfloat16)
            x = tl.load(
                X + m[None, None, :].to(tl.int64) * x_stride + col[:, :, None],
                m_ok[None, None, :], 0,
            ).to(tl.bfloat16)
            sc = tl.load(
                WS + n[None, :].to(tl.int64) * (K // 32) + grp[:, None],
                n_ok[None, :], 0,
            )
            acc = tl.fma(tl.dot(w, x), sc[:, :, None].to(tl.float32), acc)
        y = tl.trans(tl.sum(acc, 0))
        tl.store(
            Y + m[:, None].to(tl.int64) * out_stride + n[None, :],
            y.to(OUT_DTYPE),
            m_ok[:, None] & n_ok[None, :],
        )
