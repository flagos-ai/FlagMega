# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Contiguous BF16 matrix multiplication tiles for SM120."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def contiguous_matmul_sm120(X, W, OUTPUT, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                           BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                           WM: tl.constexpr, WN: tl.constexpr, TASK=None):
    pid = tl.program_id(0) if TASK is None else TASK
    tiles_n: tl.constexpr = (N + BN - 1) // BN
    row = pid // tiles_n * BM
    col = pid % tiles_n * BN
    m = row + tl.arange(0, BM)
    n = col + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + kk
        a = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0)
        b = tl.load(W + n[None, :] * K + k[:, None], (n[None, :] < N) & (k[:, None] < K), 0)
        acc = tl.dot(a, b, acc)
    # Keep the output address independent of the input operand address trees.
    result_row_offsets = tl.arange(0, BM) * N
    result_col_offsets = tl.arange(0, BN)
    output = tle.gpu.set_layout(OUTPUT + row * N + col + result_row_offsets[:, None] + result_col_offsets[None, :],
                                layout)
    tl.store(output, acc, (m[:, None] < M) & (n[None, :] < N))
