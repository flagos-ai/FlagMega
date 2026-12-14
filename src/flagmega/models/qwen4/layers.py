# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-token, single-stream ordinary kernels for the Qwen4 text model."""
import triton
import triton.language as tl

from .quant import packed_value


@triton.jit
def sigmoid(x):
    return tl.div_rn(1.0, 1.0 + tl.exp(-x))


@triton.jit
def start_embedding(W, Token, HC):
    k = tl.arange(0, 2048)
    tok = tl.load(Token).to(tl.int64)
    x = packed_value(W, tok * 1408, k, (tok >= 0) & (tok < 248320), 13)
    tl.store(HC + tl.program_id(0) * 2048 + k, x)


@triton.jit
def rms(X, W, Y, D: tl.constexpr, PER_GROUP: tl.constexpr, MATCH_GGML: tl.constexpr = False):
    g = tl.program_id(0)
    i = tl.arange(0, D)
    x = tl.load(X + g * D + i)
    w = tl.load(W + (g * D if PER_GROUP else 0) + i)
    if MATCH_GGML:
        # GGML widens each FP32 square before summing into ggml_float.
        mean = (tl.sum((x * x).to(tl.float64), 0) / D).to(tl.float32)
        scale = tl.div_rn(1., tl.sqrt_rn(mean + 1.0e-6))
    else:
        scale = tl.rsqrt(tl.sum(x * x, 0) / D + 1.0e-6)
    tl.store(Y + g * D + i, (x * scale) * w)


@triton.jit
def silu_scaled(X, Y, N: tl.constexpr, BLOCK: tl.constexpr, SCALE: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, 0) * SCALE
    tl.store(Y + i, x * sigmoid(x), i < N)


@triton.jit
def hc_reduce(X, Gate, Y):
    k = tl.program_id(0) * 256 + tl.arange(0, 256)
    sum_v = tl.full((256,), 0., tl.float32)
    for s in tl.static_range(4):
        at = s * 2048 + k
        sum_v += tl.load(X + at) * sigmoid(tl.load(Gate + at))
    tl.store(Y + k, sum_v * .25)


@triton.jit
def hc_residual(Res, Delta, DownInject):
    g = tl.program_id(0)
    i = tl.program_id(1) * 256 + tl.arange(0, 256)
    x = tl.load(Res + g * 2048 + i)
    inject = sigmoid(.25 * tl.load(DownInject + 256 + g)) * 2.
    tl.store(Res + g * 2048 + i, x + inject * tl.load(Delta + i))


@triton.jit
def gate_up(Gate, Up, Y, N: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    g = tl.load(Gate + i, i < N, 0)
    u = tl.load(Up + i, i < N, 0)
    tl.store(Y + i, (g * sigmoid(g)) * u, i < N)


@triton.jit
def route_top8(X, IDs, Prob):
    i = tl.arange(0, 256)
    v = tl.load(X + i)
    top = tl.max(v, 0)
    probs = tl.exp(v - top)
    total = tl.sum(probs, 0)
    picked_sum = 0.0
    routes = tl.arange(0, 8)
    indices = tl.full((8,), 0, tl.int32)
    picked = tl.full((8,), 0.0, tl.float32)
    for r in tl.static_range(8):
        best = tl.max(v, 0)
        pos = tl.min(tl.where(v == best, i, 256), 0)
        p = tl.exp(best - top) / total
        indices = tl.where(routes == r, pos, indices)
        picked = tl.where(routes == r, p, picked)
        picked_sum += p
        v = tl.where(i == pos, -float('inf'), v)
    tl.store(IDs + routes, indices)
    tl.store(Prob + routes, picked / tl.maximum(picked_sum, 6.103515625e-5))


@triton.jit
def moe_combine(Down, Prob, Shared, SharedRouter, Y):
    k = tl.program_id(0) * 256 + tl.arange(0, 256)
    scale = sigmoid(tl.load(SharedRouter))
    acc = tl.full((256,), 0., tl.float32)
    for r in tl.static_range(8):
        acc += tl.load(Down + r * 2048 + k) * tl.load(Prob + r)
    tl.store(Y + k, acc + scale * tl.load(Shared + k))


@triton.jit
def gdn_convolution(Raw, History, W, Out):
    k = tl.program_id(0) * 256 + tl.arange(0, 256)
    p = k * 3
    a = tl.load(History + p)
    b = tl.load(History + p + 1)
    c = tl.load(History + p + 2)
    d = tl.load(Raw + k)
    r = ((a * tl.load(W + 4 * k) + b * tl.load(W + 4 * k + 1))
         + c * tl.load(W + 4 * k + 2)) + d * tl.load(W + 4 * k + 3)
    tl.store(History + p, b)
    tl.store(History + p + 1, c)
    tl.store(History + p + 2, d)
    tl.store(Out + k, r * sigmoid(r))


@triton.jit
def gdn_l2(Conv, Qk):
    h = tl.program_id(0)
    i = h * 128 + tl.arange(0, 128)
    a = tl.load(Conv + i)
    # Reference is RMS with eps/128, followed by 1/sqrt(128); it is
    # not the usual GGML L2-norm with an epsilon clamp on the norm.
    scale = tl.rsqrt(tl.sum(a * a, 0) / 128. + (1.0e-6 / 128.))
    tl.store(Qk + i, (a * scale) * 0.08838834764831845)


@triton.jit
def gdn_update(Conv, Qk, BA, A, DT, State, Core):
    h = tl.program_id(0)
    i = tl.arange(0, 128)
    j = tl.program_id(1) * 4 + tl.arange(0, 4)
    hk = h % 16  # Q/K heads repeat as a tile, NOT as adjacent groups.
    b = sigmoid(tl.load(BA + h))
    dt = tl.load(BA + 32 + h) + tl.load(DT + h)
    decay = tl.exp(tl.load(A + h) * tl.where(dt > 20.0, dt, tl.log(1. + tl.exp(dt))))
    q = tl.load(Qk + hk * 128 + i)
    k = tl.load(Qk + 2048 + hk * 128 + i)
    v = tl.load(Conv + 4096 + h * 128 + j)
    where = (h * 128 + j[:, None]) * 128 + i[None, :]
    s = tl.load(State + where) * decay
    rec = tl.sum(s * k[None, :], 1)
    s = s + ((v - rec) * b)[:, None] * k[None, :]
    out = tl.sum(s * q[None, :], 1) * 0.08838834764831845
    tl.store(State + where, s)
    tl.store(Core + h * 128 + j, out)


@triton.jit
def gdn_output_norm_gate(Core, Raw, W, Y):
    h = tl.program_id(0)
    i = tl.arange(0, 128)
    idx = h * 128 + i
    v = tl.load(Core + idx)
    z = tl.load(Raw + 8192 + idx)
    scale = tl.rsqrt(tl.sum(v * v, 0) / 128. + 1.0e-6)
    tl.store(Y + idx, (v * scale * tl.load(W + i)) * sigmoid(z))


@triton.jit
def ple_gather(W, Token, Prev, Offsets, Sizes, Multipliers, Rows, Y):
    h = tl.program_id(0)
    eos = 248044
    cur = tl.load(Token).to(tl.uint64)
    p0 = tl.load(Prev)
    p1 = tl.load(Prev + 1)
    cut = (p0 < 0) | (p0 == eos)
    last = tl.where(cut, eos, p0).to(tl.uint64)
    older = tl.where(cut | (p1 < 0), eos, p1).to(tl.uint64)
    x = (cur * tl.load(Multipliers)) ^ (last * tl.load(Multipliers + 1))
    if h >= 8:
        x = x ^ (older * tl.load(Multipliers + 2))
    row = ((x % tl.load(Sizes + h).to(tl.uint64)).to(tl.int64) + tl.load(Offsets + h))
    p = tl.arange(0, 128)
    y = packed_value(W, row * 72, p, (row >= 0) & (row < 160003584), 20)
    tl.store(Y + h * 128 + p, y)
    tl.store(Rows + h, row.to(tl.int32))


@triton.jit
def ple_gate(Q, K, V, Gate, Gated):
    h = tl.program_id(0)
    k = tl.arange(0, 2048)
    where = h * 2048 + k
    d = tl.sum(tl.load(Q + where) * tl.load(K + where), 0) * 0.02209708691207961
    signed = tl.where(d > 0, 1., tl.where(d < 0, -1., 0.))
    g = sigmoid(signed * tl.sqrt(tl.maximum(tl.abs(d), 1.0e-6)))
    tl.store(Gate + h, g)
    tl.store(Gated + where, g * tl.load(V + k))


@triton.jit
def ple_add(Res, Gated, Norm, History, W, Pos):
    k = tl.program_id(0) * 256 + tl.arange(0, 256)
    ring = tl.load(Pos) % 9
    a = tl.load(History + ring * 8192 + k)
    b = tl.load(History + ((ring + 3) % 9) * 8192 + k)
    c = tl.load(History + ((ring + 6) % 9) * 8192 + k)
    d = tl.load(Norm + k)
    r = ((a * tl.load(W + 4 * k).to(tl.float32) + b * tl.load(W + 4 * k + 1).to(tl.float32))
         + c * tl.load(W + 4 * k + 2).to(tl.float32)) + d * tl.load(W + 4 * k + 3).to(tl.float32)
    tl.store(History + ring * 8192 + k, d)
    tl.store(Res + k, tl.load(Res + k) + (tl.load(Gated + k) + r * sigmoid(r)))


@triton.jit
def advance(Token, Prev, Pos):
    previous = tl.load(Prev)
    token = tl.load(Token)
    tl.store(Prev + 1, previous)
    tl.store(Prev, token)
    tl.store(Pos, tl.load(Pos) + 1)


@triton.jit
def argmax_chunks(Logits, Values, Ids, N: tl.constexpr, BLOCK: tl.constexpr):
    p = tl.program_id(0)
    k = p * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(Logits + k, k < N, -float('inf'))
    m = tl.max(v, 0)
    i = tl.min(tl.where((v == m) & (k < N), k, N), 0)
    tl.store(Values + p, m)
    tl.store(Ids + p, i)


@triton.jit
def argmax_feedback(Values, Ids, Token, Next, N: tl.constexpr, BLOCK: tl.constexpr):
    k = tl.arange(0, BLOCK)
    v = tl.load(Values + k, k < N, -float('inf'))
    i = tl.load(Ids + k, k < N, 0x7fffffff)
    m = tl.max(v, 0)
    out = tl.min(tl.where(v == m, i, 0x7fffffff), 0)
    tl.store(Next, out)
    tl.store(Token, out)  # True next-step feedback: exactly one uint32 store.