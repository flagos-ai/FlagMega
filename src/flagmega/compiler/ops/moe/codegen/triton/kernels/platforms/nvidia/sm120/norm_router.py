# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 warp-FMA router with a CTA-local RMSNorm prologue."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

_ACTIVATION_LAYOUT = tl.constexpr(gpu.swizzled_shared_layout.make_default(2))


@triton.jit
def norm_router_warp_fma(
    x, gamma, weight, norm, logits, tokens, x_stride, norm_stride, out_stride,
    K: tl.constexpr, PAD_K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr, EPS: tl.constexpr, WEIGHT_BIAS: tl.constexpr,
):
    tiles: tl.constexpr = triton.cdiv(N, ROWS)
    tile = tl.program_id(0) % tiles
    token = tl.program_id(0) // tiles
    if token >= tokens:
        return
    col = tl.arange(0, PAD_K)
    src = tl.load(x + token.to(tl.int64) * x_stride + col, col < K, 0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(src * src, 0) * (1.0 / K) + EPS)
    scale = tl.load(gamma + col, col < K, 0.0).to(tl.float32) + WEIGHT_BIAS
    values = (src * inv_rms * scale).to(tl.bfloat16)
    # All projection tiles need the same row, but only one publishes it for the experts.
    if tile == 0:
        tl.store(norm + token.to(tl.int64) * norm_stride + col, values, col < K)
    activation = gpu.alloc((PAD_K // BLOCK_K, BLOCK_K), tl.bfloat16, layout=_ACTIVATION_LAYOUT)
    activation.store(values.reshape(PAD_K // BLOCK_K, BLOCK_K))
    layout: tl.constexpr = gpu.BlockEncoding([1, BLOCK_K // 32], [1, 32], [ROWS, 1], [1, 0])
    expert = tile * ROWS + gpu.set_layout(tl.arange(0, ROWS), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, BLOCK_K), gpu.SlicedEncoding(0, layout))
    acc = gpu.set_layout(tl.full((ROWS, BLOCK_K), 0.0, tl.float32), layout)
    for block in range(K // BLOCK_K):
        k = block * BLOCK_K + lane
        w = tl.load(weight + expert[:, None] * K + k[None, :], expert[:, None] < N, 0.0).to(tl.float32)
        act = gpu.set_layout(activation.slot(block).load(), gpu.SlicedEncoding(0, layout)).to(tl.float32)
        acc = tl.fma(act[None, :], w, acc)
    tl.store(logits + token.to(tl.int64) * out_stride + expert, tl.sum(acc, 1), expert < N)
