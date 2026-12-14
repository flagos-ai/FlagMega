# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged Qwen Sparse Attention for an ordinary single-token decode stream."""
import triton
import triton.language as tl

from .layers import sigmoid


@triton.jit
def physical(index, Page, mask):
    return tl.load(Page + index // 256, mask, other=0) * 256 + index % 256


@triton.jit
def normalized_rope(X, W, group, pos, D: tl.constexpr, STRIDE: tl.constexpr):
    i = tl.arange(0, D)
    x = tl.load(X + group * STRIDE + i)
    scale = tl.rsqrt(tl.sum(x * x, 0) / D + 1.0e-6)
    norm = (x * scale) * tl.load(W + i)
    # All sections used by this text checkpoint have the same scalar position.
    # GGML's IMRoPE pairs the two 32-wide halves of the first 64 channels.
    j = i % 32
    theta = tl.exp((-16.11809565095832 / 32.0) * j.to(tl.float32)) * pos.to(tl.float32)
    rotated = tl.gather(norm, i ^ 32, 0)
    r = norm * tl.cos(theta) + rotated * tl.sin(theta) * tl.where(i < 32, -1.0, 1.0)
    return tl.where(i < 64, r, norm)


@triton.jit
def qk_rope_write(QG, K, V, QNorm, KNorm, Q, CacheK, CacheV, Pos, Page):
    h = tl.program_id(0)
    pos = tl.load(Pos)
    i = tl.arange(0, 256)
    q = normalized_rope(QG, QNorm, h, pos, 256, 512)
    tl.store(Q + h * 256 + i, q)
    if h < 2:
        k = normalized_rope(K, KNorm, h, pos, 256, 256)
        v = tl.load(V + h * 256 + i)
        off = physical(pos, Page, True) * 512 + h * 256 + i
        tl.store(CacheK + off, k)
        tl.store(CacheV + off, v)


@triton.jit
def index_write(K, Raw, Pool, Norm, Pos, Page):
    pos = tl.load(Pos)
    i = tl.arange(0, 128)
    dst = physical(pos, Page, True)
    x = tl.load(K + i).to(tl.float16).to(tl.float32)
    tl.store(Raw + dst * 128 + i, x)
    if pos % 4 == 3:
        group = pos - 3
        rep = physical(group, Page, True)
        a = tl.load(Raw + rep * 128 + i).to(tl.float32)
        b = tl.load(Raw + physical(group + 1, Page, True) * 128 + i).to(tl.float32)
        c = tl.load(Raw + physical(group + 2, Page, True) * 128 + i).to(tl.float32)
        p = ((a + b) + (c + x)) * .25
        norm = (p * tl.rsqrt(tl.sum(p * p, 0) / 128. + 1.0e-6)) * tl.load(Norm + i)
        theta = tl.exp((-16.11809565095832 / 32.0) * (i % 32).to(tl.float32)) * group.to(tl.float32)
        rotated = tl.gather(norm, i ^ 32, 0)
        r = norm * tl.cos(theta) + rotated * tl.sin(theta) * tl.where(i < 32, -1., 1.)
        tl.store(Pool + rep * 128 + i, tl.where(i < 64, r, norm))


@triton.jit
def index_query(X, Norm, Y, Pos):
    h = tl.program_id(0)
    pos = tl.load(Pos)
    q = normalized_rope(X, Norm, h, pos, 128, 128)
    tl.store(Y + h * 128 + tl.arange(0, 128), q)


@triton.jit
def index_score(IQ, Pool, Page, Pos, Score, NPOOL: tl.constexpr):
    p = tl.program_id(0) * 4 + tl.arange(0, 4)
    pos = tl.load(Pos)
    full = (pos + 1) // 4
    i = tl.arange(0, 128)
    act = (p < full) & (p < NPOOL)
    at = physical(p * 4, Page, act)
    x = tl.load(Pool + at[:, None] * 128 + i[None, :], act[:, None], other=0).to(tl.float32)
    y = tl.full((4,), 0.0, tl.float32)
    for h in tl.static_range(4):
        q = tl.load(IQ + h * 128 + i)
        y += tl.maximum(tl.sum(x * q[None, :], 1), 0.) * 0.08838834764831845
    tl.store(Score + p, tl.where(act, y, -float('inf')), p < NPOOL)


@triton.jit
def select_blocks(Score, Pos, Keep, Sel, NPOOL: tl.constexpr, BS: tl.constexpr):
    count = (tl.load(Pos) + 1) // 4
    i = tl.arange(0, BS)
    if count <= 512:
        keep = i < count
        sel = i
    else:
        # Nonnegative finite scores sort in uint32 bit order. Pack a descending
        # tiebreak in the low bits, so sorting single keys returns source IDs.
        s = tl.load(Score + i, (i < NPOOL) & (i < count), -1.0)
        key = (s.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | (0xffffffff - i.to(tl.uint64))
        key = tl.where(i < count, key, 0)
        sorted_key = tl.sort(key, descending=True)
        sel = (0xffffffff - (sorted_key & 0xffffffff)).to(tl.int32)
        # Ordinary kernel boundary before writing selected bits (below).
        keep = tl.full((BS,), False, tl.int1)
    tl.store(Keep + i, keep, i < NPOOL)
    tl.store(Sel + i, tl.where(i < tl.minimum(count, 512), sel, -1), i < 512)


@triton.jit
def mark_blocks(Sel, Keep):
    i = tl.arange(0, 512)
    sel = tl.load(Sel + i)
    tl.store(Keep + sel, True, sel >= 0)


@triton.jit
def attention_logits(Q, K, Score, Pos, Page, Keep, CONTEXT: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1) * 4 + tl.arange(0, 4)
    d = tl.arange(0, 256)
    pos = tl.load(Pos)
    full = (pos + 1) // 4
    kept = tl.load(Keep + t // 4, t < CONTEXT, other=0)
    valid = (t <= pos) & (t < CONTEXT) & ((t // 4 >= full) | kept)
    p = physical(t, Page, valid)
    q = tl.load(Q + h * 256 + d)  # GGML CPU ext matmul widens cached K, keeping Q in FP32.
    k = tl.load(K + p[:, None] * 512 + h // 8 * 256 + d[None, :], valid[:, None], other=0).to(tl.float32)
    s = tl.sum(k * q[None, :], 1) * .0625
    tl.store(Score + h * CONTEXT + t, tl.where(valid, s, -float('inf')), t < CONTEXT)


@triton.jit
def attention_softmax(Logit, Prob, CONTEXT: tl.constexpr, BS: tl.constexpr):
    h = tl.program_id(0)
    t = tl.arange(0, BS)
    l = tl.load(Logit + h * CONTEXT + t, t < CONTEXT, -float('inf'))
    v = tl.exp(l - tl.max(l, 0))
    tl.store(Prob + h * CONTEXT + t, v / tl.sum(v, 0), t < CONTEXT)


@triton.jit
def attention_value(V, Prob, QG, Pos, Page, Y, Pregate, CONTEXT: tl.constexpr, DEBUG: tl.constexpr):
    h = tl.program_id(0)
    d = tl.program_id(1) * 8 + tl.arange(0, 8)
    pos = tl.load(Pos)
    tt = tl.arange(0, 64)
    s = tl.full((64, 8), 0., tl.float32)
    for t0 in range((pos + 64) // 64):
        t = t0 * 64 + tt
        p = tl.load(Prob + h * CONTEXT + t, t <= pos, other=0)
        slot = physical(t, Page, (t <= pos) & (p != 0.))
        v = tl.load(V + slot[:, None] * 512 + h // 8 * 256 + d[None, :],
                    ((t <= pos) & (p != 0.))[:, None], other=0.).to(tl.float32)
        s += p[:, None] * v
    out = tl.sum(s, 0)
    if DEBUG:
        tl.store(Pregate + h * 256 + d, out)
    gate = sigmoid(tl.load(QG + h * 512 + 256 + d))
    tl.store(Y + h * 256 + d, out * gate)
