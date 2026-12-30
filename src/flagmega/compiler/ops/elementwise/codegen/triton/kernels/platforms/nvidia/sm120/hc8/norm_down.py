# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 fused [gated_residual_add] + rms_norm + HC8 q8_0 down [+ up_collapse] kernels."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.elementwise.codegen.triton.kernels.platforms.nvidia.sm120.hc8_mix import (
    _hc8_quantize_32,
    hc8_q8_dp4a_m8,
    hc8_q8_int8_mma,
    hc8_up_collapse_m8,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.q6_k_dp4a import _word_codes


@triton.jit
def hc8_inject_norm_q8_m8(
    Streams, Branch, Gate, Affine, Updated, Norm, Codes, Scales,
    tokens, streams_stride, branch_stride, gate_stride, norm_stride,
    HAS_RESIDUAL: tl.constexpr, GATE_COL_OFFSET: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_BIAS: tl.constexpr,
    InvRms=None, WRITE_NORM: tl.constexpr = True, PDL: tl.constexpr = False,
):
    """Single-pass optional gated residual add + RMSNorm + quad-interleaved Q8 prep (M <= 16)."""
    if PDL:
        pdl.wait()
    stream = tl.program_id(0)
    token = tl.program_id(1)
    if token >= tokens:
        if PDL:
            pdl.launch_dependents()
        return
    col = tl.arange(0, 2048)
    s_off = token.to(tl.int64) * streams_stride + stream * 2048 + col
    val = tl.load(Streams + s_off).to(tl.float32)
    if HAS_RESIDUAL:
        g = tl.load(Gate + token.to(tl.int64) * gate_stride + GATE_COL_OFFSET + stream).to(tl.float32)
        if GATE_IN_SCALE != 0.0:
            g = tl.sigmoid(g * GATE_IN_SCALE) * GATE_OUT_SCALE
        br = tl.load(Branch + token.to(tl.int64) * branch_stride + col).to(tl.float32)
        val = val + br * g
        tl.store(Updated + s_off, val)
    inv = tl.rsqrt(tl.sum(val * val, axis=0) * (1.0 / 2048.0) + EPSILON)
    w = tl.load(Affine + stream * 2048 + col).to(tl.float32) + WEIGHT_BIAS
    normed = val * inv * w
    if WRITE_NORM:
        tl.store(Norm + token.to(tl.int64) * norm_stride + stream * 2048 + col, normed)
    else:
        tl.store(InvRms + token.to(tl.int64) * 4 + stream, inv)
    q, d = _hc8_quantize_32(normed.reshape(64, 32))
    word = tl.arange(0, 512)
    hc = stream * 16 + (word // 32)
    c_dst = (token // 8) * 16384 + hc * 256 + ((token % 8) // 4) * 128 + (word % 32) * 4 + (token % 4)
    if PDL:
        pdl.launch_dependents()
    tl.store(Codes + c_dst, _word_codes(q, 64).reshape(512))
    g_idx = stream * 64 + tl.arange(0, 64)
    tl.store(Scales + (token // 8) * 2048 + g_idx * 8 + (token % 8), d)


@triton.jit
def hc8_inject_norm_pack_prefill(
    Streams, Branch, Gate, Affine, Updated, Norm, DenseX, ScaleX,
    tokens, streams_stride, branch_stride, gate_stride, norm_stride,
    HAS_RESIDUAL: tl.constexpr, GATE_COL_OFFSET: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_BIAS: tl.constexpr,
    InvRms=None, WRITE_NORM: tl.constexpr = True,
):
    """Flat (tok, stream) optional gated residual add + RMSNorm + per-stream INT8 pack for prefill."""
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    col = tl.arange(0, 2048)
    dx_i8 = DenseX.to(tl.pointer_type(tl.int8))
    total = tokens * 4
    for task in tl.range(base_tid, total, stride):
        tok = task // 4
        stream = task % 4
        tok64 = tok.to(tl.int64)
        s_off = tok64 * streams_stride + stream * 2048 + col
        val = tl.load(Streams + s_off, eviction_policy="evict_first").to(tl.float32)
        if HAS_RESIDUAL:
            g = tl.load(Gate + tok64 * gate_stride + GATE_COL_OFFSET + stream).to(tl.float32)
            if GATE_IN_SCALE != 0.0:
                g = tl.sigmoid(g * GATE_IN_SCALE) * GATE_OUT_SCALE
            br = tl.load(Branch + tok64 * branch_stride + col).to(tl.float32)
            val = val + br * g
            tl.store(Updated + s_off, val)
        inv = tl.rsqrt(tl.sum(val * val, axis=0) * (1.0 / 2048.0) + EPSILON)
        w = tl.load(Affine + stream * 2048 + col).to(tl.float32) + WEIGHT_BIAS
        normed = val * inv * w
        if WRITE_NORM:
            tl.store(Norm + tok64 * norm_stride + stream * 2048 + col, normed)
        else:
            tl.store(InvRms + tok64 * 4 + stream, inv)
        amax = tl.max(tl.abs(normed), axis=0)
        seg_sc = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
        q = libdevice.rint(normed * tl.div_rn(1.0, seg_sc)).to(tl.int8)
        tl.store(dx_i8 + tok64 * 8192 + stream * 2048 + col, q)
        tl.store(ScaleX + tok64 * 4 + stream, seg_sc)


@triton.jit
def hc8_pack_weights_prefill(
    Weight, WScales, DenseW, ScaleW,
    N: tl.constexpr, K: tl.constexpr,
):
    """Pack only group-32 q8_0 down weights into K//2048 INT8 segments (X already packed)."""
    tl.static_assert(K % 2048 == 0)
    segs: tl.constexpr = K // 2048
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    col = tl.arange(0, 2048)
    g64 = tl.arange(0, 64)
    dw_i8 = DenseW.to(tl.pointer_type(tl.int8))
    for pid in tl.range(base_tid, N, stride):
        for s in tl.static_range(segs):
            c = tl.load(Weight + pid.to(tl.int64) * K + s * 2048 + col).to(tl.int8, bitcast=True)
            sc = tl.load(WScales + pid.to(tl.int64) * (K // 32) + s * 64 + g64).to(tl.float32)
            deq = (c.reshape(64, 32).to(tl.float32) * sc[:, None]).reshape(2048)
            amax = tl.max(tl.abs(deq), axis=0)
            seg_sc = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
            q = libdevice.rint(deq * tl.div_rn(1.0, seg_sc)).to(tl.int8)
            tl.store(dw_i8 + pid.to(tl.int64) * K + s * 2048 + col, q)
            tl.store(ScaleW + pid.to(tl.int64) * segs + s, seg_sc)


@triton.jit
def hc8_preq_head_prefill(
    Head, Hi, Hs, InjOut, tokens, head_stride, inj_stride,
    RANK: tl.constexpr, HEAD_SCALE: tl.constexpr, HEAD_SILU: tl.constexpr,
    HAS_INJECTION: tl.constexpr, INJ_IN_SCALE: tl.constexpr, INJ_OUT_SCALE: tl.constexpr, INJ_DTYPE: tl.constexpr,
):
    """Pre-quantize [T, 256] HC8 down head once to group-32 INT8 and emit optional injection gate."""
    tl.static_assert(RANK == 256)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    k32 = tl.arange(0, 32)
    g8 = tl.arange(0, 8)
    hi_i8 = Hi.to(tl.pointer_type(tl.int8))
    j4 = tl.arange(0, 4)
    for tok in tl.range(base_tid, tokens, stride):
        t64 = tok.to(tl.int64)
        vals = tl.load(Head + t64 * head_stride + g8[:, None] * 32 + k32[None, :]).to(tl.float32)
        if HEAD_SCALE != 1.0:
            vals = vals * HEAD_SCALE
        if HEAD_SILU:
            vals = vals * tl.sigmoid(vals)
        q, sc = _hc8_quantize_32(vals)
        tl.store(hi_i8 + t64 * 256 + g8[:, None] * 32 + k32[None, :], q.to(tl.int8))
        tl.store(Hs + t64 * 8 + g8, sc)
        if HAS_INJECTION:
            raw_inj = tl.load(Head + t64 * head_stride + RANK + j4).to(tl.float32)
            inj = INJ_OUT_SCALE * tl.sigmoid(INJ_IN_SCALE * raw_inj)
            tl.store(InjOut + t64 * inj_stride + j4, inj.to(INJ_DTYPE))


@triton.jit
def hc8_up_collapse_seq_prefill(
    Hi, Hs, StreamSrc, InvRms, Affine, UpWeight, UpScales, MixedOut, TapOut,
    tokens, src_stride, mixed_stride, tap_stride,
    HIDDEN: tl.constexpr, STREAM_SCALE: tl.constexpr, WEIGHT_BIAS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    OUT_DTYPE: tl.constexpr, HAS_TAP: tl.constexpr,
):
    """Stream-sequential BM=64 BN=64 INT8-TC HC8 up+collapse reconstructing norm from InvRms (0 spill)."""
    tiles_n: tl.constexpr = HIDDEN // BN
    tiles_m = tl.cdiv(tokens, BM)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    k32 = tl.arange(0, 32)
    hi_i8 = Hi.to(tl.pointer_type(tl.int8))
    for task in tl.range(base_tid, tiles_m * tiles_n, stride):
        pid_m = task // tiles_n
        pid_n = task % tiles_n
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        m_ok = m < tokens
        m64 = m[:, None].to(tl.int64)
        mixed = tl.zeros((BM, BN), tl.float32)
        for s_idx in tl.range(4, loop_unroll_factor=1):
            ws = s_idx * HIDDEN + n
            logit = tl.zeros((BM, BN), tl.float32)
            for g in tl.range(0, 8, num_stages=STAGES):
                k = g * 32 + k32
                hi = tl.load(hi_i8 + m64 * 256 + k[None, :], m_ok[:, None], 0, eviction_policy="evict_last")
                hs = tl.load(Hs + m.to(tl.int64) * 8 + g, m_ok, 0.0, eviction_policy="evict_last")
                c = tl.load(
                    UpWeight + ws[:, None].to(tl.int64) * 256 + k[None, :],
                    eviction_policy="evict_first",
                ).to(tl.int8, bitcast=True)
                sc = tl.load(UpScales + ws.to(tl.int64) * 8 + g, eviction_policy="evict_first").to(tl.float32)
                logit += tl.dot(hi, tl.trans(c), out_dtype=tl.int32).to(tl.float32) * (hs[:, None] * sc[None, :])
            sx = tl.load(
                StreamSrc + m64 * src_stride + ws[None, :], m_ok[:, None], 0.0, eviction_policy="evict_first",
            ).to(tl.float32)
            inv = tl.load(InvRms + m.to(tl.int64) * 4 + s_idx, m_ok, 0.0).to(tl.float32)
            aff = tl.load(Affine + ws).to(tl.float32) + WEIGHT_BIAS
            mixed += (sx * inv[:, None] * aff[None, :]) * tl.sigmoid(logit)
        res = mixed * STREAM_SCALE
        tl.store(MixedOut + m64 * mixed_stride + n[None, :], res.to(OUT_DTYPE), m_ok[:, None])
        if HAS_TAP:
            tl.store(TapOut + m64 * tap_stride + n[None, :], res.to(tl.bfloat16), m_ok[:, None])


@triton.jit
def dispatch_hc8_norm_down_m8(
    Streams, Branch, Gate, Affine, Weight, WScales, Updated, Norm, Down,
    Codes, Scales, tokens, streams_stride, branch_stride, gate_stride, norm_stride, down_stride,
    N: tl.constexpr, K: tl.constexpr, WARPS: tl.constexpr, GROUPS: tl.constexpr, OUT_DTYPE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr, GATE_COL_OFFSET: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_BIAS: tl.constexpr, PHASE: tl.constexpr, PDL: tl.constexpr = False,
    HAS_UP: tl.constexpr = False, InvRms=None, UpWeight=None, UpScales=None,
    MixedOut=None, mixed_stride=2048, MIXED_DTYPE: tl.constexpr = tl.float32,
    STREAM_SCALE: tl.constexpr = 0.5, HEAD_SCALE: tl.constexpr = 0.25, HEAD_SILU: tl.constexpr = True,
    InjOut=None, inj_stride=4, HAS_INJECTION: tl.constexpr = False,
    INJ_IN_SCALE: tl.constexpr = 0.25, INJ_OUT_SCALE: tl.constexpr = 2.0, INJ_DTYPE: tl.constexpr = tl.float32,
    TapOut=None, tap_stride=2048, HAS_TAP: tl.constexpr = False,
):
    """Multi-phase SM120 HC8 [inject+]norm+q8_prep, DP4A down, and optional fused up+collapse (M <= 16)."""
    if PHASE == 0:
        hc8_inject_norm_q8_m8(
            Streams, Branch, Gate, Affine, Updated, Norm, Codes, Scales,
            tokens, streams_stride, branch_stride, gate_stride, norm_stride,
            HAS_RESIDUAL, GATE_COL_OFFSET, GATE_IN_SCALE, GATE_OUT_SCALE, EPSILON, WEIGHT_BIAS,
            InvRms, not HAS_UP, PDL,
        )
    elif PHASE == 1:
        hc8_q8_dp4a_m8(Codes, Scales, Weight, WScales, Down, tokens, down_stride, N, K, WARPS, GROUPS, OUT_DTYPE, PDL)
    else:
        src = Updated if HAS_RESIDUAL else Streams
        hc8_up_collapse_m8(
            Down, src, UpWeight, UpScales, MixedOut, tokens,
            down_stride, streams_stride, mixed_stride,
            2048, 256, STREAM_SCALE, 32, GROUPS, MIXED_DTYPE,
            HEAD_SCALE, HEAD_SILU,
            InjOut, inj_stride, HAS_INJECTION, INJ_IN_SCALE, INJ_OUT_SCALE, INJ_DTYPE,
            TapOut, tap_stride, HAS_TAP, PDL, InvRms, Affine, WEIGHT_BIAS, True,
        )


@triton.jit
def dispatch_hc8_norm_down_prefill(
    Streams, Branch, Gate, Affine, Weight, WScales, Updated, Norm, Down,
    DenseX, ScaleX, DenseW, ScaleW, tokens, streams_stride, branch_stride, gate_stride, norm_stride, down_stride,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr, GATE_COL_OFFSET: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr, GATE_OUT_SCALE: tl.constexpr,
    EPSILON: tl.constexpr, WEIGHT_BIAS: tl.constexpr, PHASE: tl.constexpr,
    HAS_UP: tl.constexpr = False, InvRms=None, Hi=None, Hs=None, UpWeight=None, UpScales=None,
    MixedOut=None, mixed_stride=2048, MIXED_DTYPE: tl.constexpr = tl.float32,
    STREAM_SCALE: tl.constexpr = 0.5, HEAD_SCALE: tl.constexpr = 0.25, HEAD_SILU: tl.constexpr = True,
    InjOut=None, inj_stride=4, HAS_INJECTION: tl.constexpr = False,
    INJ_IN_SCALE: tl.constexpr = 0.25, INJ_OUT_SCALE: tl.constexpr = 2.0, INJ_DTYPE: tl.constexpr = tl.float32,
    TapOut=None, tap_stride=2048, HAS_TAP: tl.constexpr = False,
):
    """Multi-phase SM120 HC8 prefill: [inject+]norm+pack, pack_w, down_mma, [preq_head, up_collapse]."""
    if PHASE == 0:
        hc8_inject_norm_pack_prefill(
            Streams, Branch, Gate, Affine, Updated, Norm, DenseX, ScaleX,
            tokens, streams_stride, branch_stride, gate_stride, norm_stride,
            HAS_RESIDUAL, GATE_COL_OFFSET, GATE_IN_SCALE, GATE_OUT_SCALE, EPSILON, WEIGHT_BIAS,
            InvRms, not HAS_UP,
        )
    elif PHASE == 1:
        hc8_pack_weights_prefill(Weight, WScales, DenseW, ScaleW, N, K)
    elif PHASE == 2:
        hc8_q8_int8_mma(DenseX, ScaleX, DenseW, ScaleW, Down, tokens, down_stride, N, K, BM, BN, BK, STAGES, OUT_DTYPE)
    elif PHASE == 3:
        hc8_preq_head_prefill(
            Down, Hi, Hs, InjOut, tokens, down_stride, inj_stride,
            256, HEAD_SCALE, HEAD_SILU, HAS_INJECTION, INJ_IN_SCALE, INJ_OUT_SCALE, INJ_DTYPE,
        )
    else:
        src = Updated if HAS_RESIDUAL else Streams
        hc8_up_collapse_seq_prefill(
            Hi, Hs, src, InvRms, Affine, UpWeight, UpScales, MixedOut, TapOut,
            tokens, streams_stride, mixed_stride, tap_stride,
            2048, STREAM_SCALE, WEIGHT_BIAS, 64, 64, 2, MIXED_DTYPE, HAS_TAP,
        )
