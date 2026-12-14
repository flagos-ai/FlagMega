# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary Triton loads of original GGML block rows; all unpacking is register-local.

On-disk block semantics are GGML's public formats, validated against b12973.
No persistent dequantized output is produced by the projection path.
"""
import triton
import triton.language as tl


@triton.jit
def load_scalar16(W, byte_offset, DTYPE: tl.constexpr, mask):
    p = W.to(tl.pointer_type(DTYPE))
    return tl.load(p + byte_offset // 2, mask, other=0).to(tl.float32)


@triton.jit
def iq4_code(code):
    # GGML IQ4 nonlinear codebook: its signed values are packed as literals;
    # nibble selection is the only variable indexing (no LUT global load).
    u = tl.where(code < 8, tl.full((), 0xf6eaddcfbfad9881, tl.uint64),
                 tl.full((), 0x7159453526190d01, tl.uint64))
    return ((u >> ((code & 7) * 8).to(tl.uint64)) & 255).to(tl.uint8).to(tl.int8).to(tl.float32)


@triton.jit
def packed_value(W, row, k, valid, ENC: tl.constexpr):
    # row is a byte offset of the bounding row, already nonnegative int64.
    if ENC == 0:
        return tl.load(W.to(tl.pointer_type(tl.float32)) + row // 4 + k, valid, other=0)
    elif ENC == 1:
        return load_scalar16(W, row + k * 2, tl.float16, valid)
    elif ENC == 30:
        return load_scalar16(W, row + k * 2, tl.bfloat16, valid)
    elif ENC == 8:
        pos = row + (k // 32) * 34
        d = load_scalar16(W, pos, tl.float16, valid)
        q = tl.load(W + pos + 2 + k % 32, valid, other=0).to(tl.int8).to(tl.float32)
        return d * q
    elif ENC == 20:
        pos = row + (k // 32) * 18
        d = load_scalar16(W, pos, tl.float16, valid)
        q = tl.load(W + pos + 2 + k % 16, valid, other=0).to(tl.uint32)
        return d * iq4_code((q >> ((k % 32) // 16 * 4)) & 15)
    elif ENC == 23:
        pos = row + (k // 256) * 136
        d = load_scalar16(W, pos, tl.float16, valid)
        group = k % 256 // 32
        lo = tl.load(W + pos + 4 + group // 2, valid, other=0).to(tl.uint32)
        hi = tl.load(W.to(tl.pointer_type(tl.uint16)) + (pos + 2) // 2, valid, other=0).to(tl.uint32)
        s = (((lo >> ((group & 1) * 4)) & 15) | (((hi >> (group * 2)) & 3) << 4)).to(tl.int32) - 32
        q = tl.load(W + pos + 8 + group * 16 + k % 16, valid, other=0).to(tl.uint32)
        return (d * s.to(tl.float32)) * iq4_code((q >> ((k % 32) // 16 * 4)) & 15)
    elif ENC == 12 or ENC == 13:
        B: tl.constexpr = 144 if ENC == 12 else 176
        pos = row + (k // 256) * B
        d = load_scalar16(W, pos, tl.float16, valid)
        dm = load_scalar16(W, pos + 2, tl.float16, valid)
        group = k % 256 // 32
        s0 = tl.load(W + pos + 4 + group % 4, valid, other=0).to(tl.uint32)
        s1 = tl.load(W + pos + 8 + group % 4, valid, other=0).to(tl.uint32)
        s2 = tl.load(W + pos + 12 + group % 4, valid, other=0).to(tl.uint32)
        s = tl.where(group < 4, s0 & 63, (s2 & 15) | ((s0 >> 6) << 4))
        m = tl.where(group < 4, s1 & 63, (s2 >> 4) | ((s1 >> 6) << 4))
        QS: tl.constexpr = 16 if ENC == 12 else 48
        ql = tl.load(W + pos + QS + group // 2 * 32 + k % 32, valid, other=0).to(tl.uint32)
        q = (ql >> ((group & 1) * 4)) & 15
        if ENC == 13:
            h = tl.load(W + pos + 16 + k % 32, valid, other=0).to(tl.uint32)
            q = q | (((h >> group) & 1) << 4)
        return (d * s.to(tl.float32)) * q.to(tl.float32) - dm * m.to(tl.float32)
    else:
        tl.static_assert(ENC == 14, 'Unsupported GGML row encoding')
        pos = row + (k // 256) * 210
        sub = k % 256 // 128
        group = k % 128 // 32
        nr = k % 32
        ql = tl.load(W + pos + sub * 64 + (group & 1) * 32 + nr, valid, other=0).to(tl.uint32)
        qh = tl.load(W + pos + 128 + sub * 32 + nr, valid, other=0).to(tl.uint32)
        s = tl.load(W + pos + 192 + k % 256 // 16, valid, other=0).to(tl.int8).to(tl.float32)
        d = load_scalar16(W, pos + 208, tl.float16, valid)
        q = (((ql >> (group // 2 * 4)) & 15) | (((qh >> (group * 2)) & 3) << 4)).to(tl.int32) - 32
        return (d * s) * q.to(tl.float32)


@triton.jit
def gather_rows(W, Rows, Experts, Y, K: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
                ROW_BYTES: tl.constexpr, ENC: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0)
    # The conversion must precede *both* the expert and row stride products.
    n = tl.load(Rows + i).to(tl.int64)
    e = tl.load(Experts + i).to(tl.int64)
    offset = (e * N + n) * ROW_BYTES
    k = tl.arange(0, BK)
    v = packed_value(W, offset, k, (n >= 0) & (n < N) & (e >= 0) & (e < E) & (k < K), ENC)
    tl.store(Y + i * K + k, v, k < K)


@triton.jit
def project(W, X, Routes, Y, K: tl.constexpr, N: tl.constexpr, E: tl.constexpr,
            ROW_BYTES: tl.constexpr, ENC: tl.constexpr, ROUTED: tl.constexpr,
            X_ROUTED: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    route = tl.program_id(1)
    if ROUTED:
        e = tl.load(Routes + route).to(tl.int64)
    else:
        e = 0
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    base = (e * N + n.to(tl.int64)) * ROW_BYTES
    kk = tl.arange(0, BK)
    acc = tl.full((BN, BK), 0.0, tl.float32)
    for chunk in range((K + BK - 1) // BK):
        k = kk + chunk * BK
        x = tl.load(X + k + (route * K if X_ROUTED else 0), k < K, other=0)
        w = packed_value(W, base[:, None], k[None, :],
                         (n[:, None] < N) & (k[None, :] < K) & (e >= 0) & (e < E), ENC)
        acc = acc + w * x[None, :]
    tl.store(Y + route * N + n, tl.sum(acc, 1), n < N)


@triton.jit
def round_even(x):
    # Triton's float-to-int conversion truncates; implement ties-to-even
    # explicitly so Q8 preparation follows GGML's x86 dot product input.
    f = tl.floor(x)
    delta = x - f
    odd = (f.to(tl.int32) & 1) != 0
    return f + ((delta > .5) | ((delta == .5) & odd)).to(tl.float32)


@triton.jit
def quant_activation_block(x, lane, ENC: tl.constexpr, QK: tl.constexpr):
    ax = tl.abs(x)
    amax = tl.max(ax, 0)
    if ENC == 8:
        scale = tl.div_rn(amax, 127.).to(tl.float16).to(tl.float32)
        inv = tl.div_rn(127., tl.where(amax == 0., 1., amax))
    else:
        best = tl.min(tl.where(ax == amax, lane, QK), 0)
        maxval = tl.sum(tl.where(lane == best, x, 0.), 0)
        inv = tl.div_rn(-127., tl.where(amax == 0., 1., maxval))
        scale = tl.where(amax == 0., 0., tl.div_rn(1., inv))
    q = tl.minimum(round_even(x * inv), 127.)
    return q, scale


@triton.jit
def prepare_activations(X, Y, K: tl.constexpr, ENC: tl.constexpr, QK: tl.constexpr):
    blk, route = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, QK)
    i = route * K + blk * QK + lane
    x = tl.load(X + i)
    if ENC == 30:
        y = x.to(tl.bfloat16).to(tl.float32)
    else:
        q, scale = quant_activation_block(x, lane, ENC, QK)
        y = q * scale
    tl.store(Y + i, y)


def launch_activations(view, source, prepared, *, routes=1):
    """Prepare the per-call GGML dot activation, never modify the packed weight."""
    enc = int(view.encoding)
    if enc not in (8, 12, 13, 14, 23, 30):
        return source
    k = view.shape[0]
    b = 32 if enc == 8 else 256
    if k % b:
        raise ValueError(f'{view.name}: partial activation group')
    prepare_activations[(k // b, routes)](source, prepared, k, enc, b, num_warps=1, enable_fp_fusion=False)
    return prepared


def launch_project(view, weight, x, y, routes=None, *, route_count=8, routed_input=False):
    """Use a validated view and preallocated inputs/outputs; Graph-safe after warmup."""
    routed = routes is not None
    k, n = view.shape[0], view.rows
    if weight.nbytes != view.nbytes or (not routed and view.experts != 1):
        raise ValueError(f'{view.name}: packed projection storage/route mismatch')
    project[(triton.cdiv(n, 4), route_count if routed else 1)](
        weight, x, x if routes is None else routes, y, k, n, view.experts,
        view.row_bytes, int(view.encoding), routed, routed_input, 4, 256,
        num_warps=4, enable_fp_fusion=False,
    )
