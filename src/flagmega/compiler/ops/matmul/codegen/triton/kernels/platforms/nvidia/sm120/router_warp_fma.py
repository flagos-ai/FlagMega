# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant warp-row FP32 projections over bounded small-token windows on SM120."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl


@triton.jit
def _warp_dot(
    x, weights, out, first_token, tokens, x_stride, out_stride,
    N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    BK: tl.constexpr, VEC: tl.constexpr, COUNT: tl.constexpr,
    OUT_DTYPE: tl.constexpr, PDL: tl.constexpr = False,
):
    layout: tl.constexpr = gpu.BlockEncoding([1, VEC], [1, 32], [ROWS, 1], [1, 0])
    k_offset = gpu.set_layout(tl.arange(0, BK), gpu.SlicedEncoding(0, layout))
    task = tl.program_id(0) % tl.cdiv(N, ROWS)
    row = task * ROWS + gpu.set_layout(tl.arange(0, ROWS), gpu.SlicedEncoding(1, layout))
    valid = row < N
    if PDL:
        pdl.prefetch_immutable(weights + row.to(tl.int64) * K, valid)
        pdl.wait()
    acc = ()
    for _ in tl.static_range(COUNT):
        acc += (gpu.set_layout(tl.zeros((ROWS, BK), tl.float32), layout),)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + k_offset
        w = tl.load(weights + row[:, None] * K + k[None, :], valid[:, None] & (k[None, :] < K), 0.0).to(tl.float32)
        updated = ()
        for offset in tl.static_range(COUNT):
            token = first_token + offset
            act = tl.load(x + token.to(tl.int64) * x_stride + k, (token < tokens) & (k < K), 0.0).to(tl.float32)
            updated += (tl.fma(act[None, :], w, acc[offset]),)
        acc = updated
    if PDL:
        pdl.launch_dependents()
    for offset in tl.static_range(COUNT):
        token = first_token + offset
        value = tl.sum(acc[offset], 1)
        tl.store(out + token.to(tl.int64) * out_stride + row, value.to(OUT_DTYPE), (token < tokens) & valid)


@triton.jit(do_not_specialize=["tokens"])
def router_warp_fma(
    x, weights, out, tokens, x_stride, out_stride,
    N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
    BK: tl.constexpr, VEC: tl.constexpr, TOKEN_TILE: tl.constexpr,
    OUT_DTYPE: tl.constexpr, PDL: tl.constexpr = False,
):
    """Keep each token's FP32 accumulation and reduction order independent of batch size."""
    first = (tl.program_id(0) // tl.cdiv(N, ROWS)) * TOKEN_TILE
    if first >= tokens:
        return
    if tokens - first <= 2:
        _warp_dot(x, weights, out, first, tokens, x_stride, out_stride, N, K, ROWS, BK, VEC, 2, OUT_DTYPE, PDL)
    elif tokens - first <= 4:
        _warp_dot(x, weights, out, first, tokens, x_stride, out_stride, N, K, ROWS, BK, VEC, 4, OUT_DTYPE, PDL)
    else:
        _warp_dot(x, weights, out, first, tokens, x_stride, out_stride, N, K, ROWS, BK, VEC, TOKEN_TILE, OUT_DTYPE, PDL)
