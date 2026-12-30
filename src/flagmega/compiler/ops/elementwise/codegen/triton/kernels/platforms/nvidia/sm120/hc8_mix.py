# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 INT8-TC and DP4A kernels for Hyper-Connections mix (hc_down & hc_up_collapse)."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.q6_k_dp4a import (
    _dp4a,
    _load4_i32,
    _word_codes,
)


@triton.jit
def _load4_f32(ptr):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        [ptr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _hc8_quantize_32(value):
    scale = tl.maximum(tl.max(tl.abs(value), 1) * (1.0 / 127.0), 1.0e-12)
    quantized = libdevice.rint(value * tl.div_rn(1.0, scale)[:, None])
    return quantized, scale


@triton.jit
def hc8_up_collapse_m8(
    Head, Norm, Weight, Scales, Output, tokens,
    head_stride, norm_stride, out_stride,
    HIDDEN: tl.constexpr, RANK: tl.constexpr, STREAM_SCALE: tl.constexpr,
    TILE_N: tl.constexpr, GROUPS: tl.constexpr, OUT_DTYPE: tl.constexpr,
    HEAD_SCALE: tl.constexpr = 1.0, HEAD_SILU: tl.constexpr = False,
    InjOut=None, inj_stride=4, HAS_INJECTION: tl.constexpr = False,
    INJ_IN_SCALE: tl.constexpr = 0.25, INJ_OUT_SCALE: tl.constexpr = 2.0, INJ_DTYPE: tl.constexpr = tl.float32,
    TapOut=None, tap_stride=2048, HAS_TAP: tl.constexpr = False, PDL: tl.constexpr = False,
    InvRms=None, Affine=None, WEIGHT_BIAS: tl.constexpr = 0.0, RECONSTRUCT_NORM: tl.constexpr = False,
):
    """Batch-invariant INT8 Tensor Core 4-stream HC8 up-projection + sigmoid + collapse (M <= 16)."""
    tl.static_assert(RANK == 256)
    pid = tl.program_id(0)
    col = pid * TILE_N + tl.arange(0, TILE_N)
    position = tl.arange(0, 16)
    k = tl.arange(0, 32)
    if PDL:
        pdl.prefetch_immutable(Weight + col.to(tl.int64) * 256)
        pdl.wait()
    num_groups = tl.cdiv(tokens, 8) if GROUPS > 1 else 1
    for group_index in tl.range(0, num_groups):
        base = group_index * 8
        token = base + position % 8
        live = (position < 8) & (token < tokens)
        if HAS_INJECTION and pid == 0:
            j = tl.arange(0, 4)
            raw_inj = tl.load(
                Head + token[:, None].to(tl.int64) * head_stride + (RANK + j[None, :]), live[:, None], 0.0,
            ).to(tl.float32)
            inj = INJ_OUT_SCALE * tl.sigmoid(INJ_IN_SCALE * raw_inj)
            tl.store(InjOut + token[:, None].to(tl.int64) * inj_stride + j[None, :], inj.to(INJ_DTYPE), live[:, None])
        codes = ()
        scales = ()
        for g in tl.static_range(8):
            offset = token[:, None].to(tl.int64) * head_stride + (g * 32 + k[None, :])
            val = tl.load(Head + offset, live[:, None], 0.0).to(tl.float32)
            if HEAD_SCALE != 1.0:
                val = val * HEAD_SCALE
            if HEAD_SILU:
                val = val * tl.sigmoid(val)
            q, sc = _hc8_quantize_32(val)
            codes += (q.to(tl.int8),)
            scales += (sc,)
        accum = tl.zeros((16, TILE_N), tl.float32)
        for stream in tl.range(4, loop_unroll_factor=1):
            row = col + stream * HIDDEN
            logit = tl.zeros((16, TILE_N), tl.float32)
            for g in tl.static_range(8):
                w = tl.load(
                    Weight + row[:, None].to(tl.int64) * 256 + g * 32 + k[None, :],
                    eviction_policy="evict_first",
                ).to(tl.int8, bitcast=True)
                s = tl.load(Scales + row.to(tl.int64) * 8 + g).to(tl.float32)
                dot = tl.dot(codes[g], tl.trans(w), out_dtype=tl.int32).to(tl.float32)
                logit = tl.fma(dot, scales[g][:, None] * s[None, :], logit)
            nx = tl.load(
                Norm + token[:, None].to(tl.int64) * norm_stride + row[None, :],
                live[:, None],
                0.0,
            ).to(tl.float32)
            if RECONSTRUCT_NORM:
                inv = tl.load(InvRms + token.to(tl.int64) * 4 + stream, live, 0.0).to(tl.float32)
                aff = tl.load(Affine + row).to(tl.float32) + WEIGHT_BIAS
                nx = nx * inv[:, None] * aff[None, :]
            accum += nx * tl.sigmoid(logit)
        result = accum * STREAM_SCALE
        if PDL and group_index == num_groups - 1:
            pdl.launch_dependents()
        tl.store(
            Output + token[:, None].to(tl.int64) * out_stride + col[None, :],
            result.to(OUT_DTYPE),
            live[:, None],
        )
        if HAS_TAP:
            tl.store(
                TapOut + token[:, None].to(tl.int64) * tap_stride + col[None, :],
                result.to(tl.bfloat16),
                live[:, None],
            )


@triton.jit
def hc8_up_collapse_prefill(
    Head, Norm, Weight, Scales, Output, tokens,
    head_stride, norm_stride, out_stride,
    HIDDEN: tl.constexpr, RANK: tl.constexpr, STREAM_SCALE: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, OUT_DTYPE: tl.constexpr,
    HEAD_SCALE: tl.constexpr = 1.0, HEAD_SILU: tl.constexpr = False,
    BK: tl.constexpr = 64, STAGES: tl.constexpr = 2,
    InjOut=None, inj_stride=4, HAS_INJECTION: tl.constexpr = False,
    INJ_IN_SCALE: tl.constexpr = 0.25, INJ_OUT_SCALE: tl.constexpr = 2.0, INJ_DTYPE: tl.constexpr = tl.float32,
    TapOut=None, tap_stride=2048, HAS_TAP: tl.constexpr = False, PDL: tl.constexpr = False,
):
    """BF16 Tensor Core 4-stream HC8 up-projection + sigmoid + collapse for prefill (M >= 17, 0 spill)."""
    tl.static_assert(RANK == 256)
    tiles_n: tl.constexpr = HIDDEN // BN
    tiles_m = tl.cdiv(tokens, BM)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    if HAS_INJECTION:
        j = tl.arange(0, 4)
        for pid_m in tl.range(base_tid, tiles_m, stride):
            m_inj = pid_m * BM + tl.arange(0, BM)
            ok_inj = m_inj < tokens
            raw_inj = tl.load(
                Head + m_inj[:, None].to(tl.int64) * head_stride + (RANK + j[None, :]), ok_inj[:, None], 0.0,
            ).to(tl.float32)
            inj = INJ_OUT_SCALE * tl.sigmoid(INJ_IN_SCALE * raw_inj)
            tl.store(
                InjOut + m_inj[:, None].to(tl.int64) * inj_stride + j[None, :],
                inj.to(INJ_DTYPE), ok_inj[:, None],
            )
    k32 = tl.arange(0, 32)
    for task in tl.range(base_tid, tiles_m * tiles_n, stride):
        pid_m = task // tiles_n
        pid_n = task % tiles_n
        m = pid_m * BM + tl.arange(0, BM)
        n = pid_n * BN + tl.arange(0, BN)
        m_ok = m < tokens
        n_ok = n < HIDDEN
        w0, w1, w2, w3 = n, HIDDEN + n, 2 * HIDDEN + n, 3 * HIDDEN + n
        l0 = tl.zeros((BM, BN), tl.float32)
        l1 = tl.zeros((BM, BN), tl.float32)
        l2 = tl.zeros((BM, BN), tl.float32)
        l3 = tl.zeros((BM, BN), tl.float32)
        for g in tl.range(0, 8, num_stages=STAGES):
            k = g * 32 + k32
            hf = tl.load(Head + m[:, None].to(tl.int64) * head_stride + k[None, :], m_ok[:, None], 0.0).to(tl.float32)
            if HEAD_SCALE != 1.0:
                hf = hf * HEAD_SCALE
            if HEAD_SILU:
                hf = hf * tl.sigmoid(hf)
            hq, hs = _hc8_quantize_32(hf)
            hi = hq.to(tl.int8)
            for s_idx in tl.static_range(4):
                ws = w0 if s_idx == 0 else (w1 if s_idx == 1 else (w2 if s_idx == 2 else w3))
                c = tl.load(
                    Weight + ws[:, None].to(tl.int64) * 256 + k[None, :],
                    n_ok[:, None], 0, eviction_policy="evict_first",
                ).to(tl.int8, bitcast=True)
                sc = tl.load(
                    Scales + ws.to(tl.int64) * 8 + g,
                    n_ok, 0.0, eviction_policy="evict_first",
                ).to(tl.float32)
                dot = tl.dot(hi, tl.trans(c), out_dtype=tl.int32).to(tl.float32) * (hs[:, None] * sc[None, :])
                if s_idx == 0:
                    l0 += dot
                elif s_idx == 1:
                    l1 += dot
                elif s_idx == 2:
                    l2 += dot
                else:
                    l3 += dot
        base_n = Norm + m[:, None].to(tl.int64) * norm_stride
        nx0 = tl.load(base_n + w0[None, :], m_ok[:, None] & n_ok[None, :], 0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nx1 = tl.load(base_n + w1[None, :], m_ok[:, None] & n_ok[None, :], 0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nx2 = tl.load(base_n + w2[None, :], m_ok[:, None] & n_ok[None, :], 0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        nx3 = tl.load(base_n + w3[None, :], m_ok[:, None] & n_ok[None, :], 0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        mixed = (
            nx0 * tl.sigmoid(l0) + nx1 * tl.sigmoid(l1) + nx2 * tl.sigmoid(l2) + nx3 * tl.sigmoid(l3)
        ) * STREAM_SCALE
        tl.store(
            Output + m[:, None].to(tl.int64) * out_stride + n[None, :],
            mixed.to(OUT_DTYPE),
            m_ok[:, None] & n_ok[None, :],
        )
        if HAS_TAP:
            tl.store(
                TapOut + m[:, None].to(tl.int64) * tap_stride + n[None, :],
                mixed.to(tl.bfloat16),
                m_ok[:, None] & n_ok[None, :],
            )


@triton.jit
def hc8_q8_prep_m8(
    X, Codes, Scales, tokens, x_stride,
    K: tl.constexpr, GROUPS: tl.constexpr, PDL: tl.constexpr = False,
):
    """Quantize [T, K] activations to group-32 INT8 interleaved by token quad with FP32 scales."""
    if PDL:
        pdl.wait()
    chunk = tl.program_id(0)
    base = tl.program_id(1) * 8 if GROUPS > 1 else 0
    if GROUPS > 1 and base >= tokens:
        if PDL:
            pdl.launch_dependents()
        return
    token = tl.arange(0, 8)
    col = tl.arange(0, 128)
    values = tl.load(
        X + (base + token[:, None]).to(tl.int64) * x_stride + chunk * 128 + col[None, :],
        base + token[:, None] < tokens,
        0.0,
    ).to(tl.float32)
    codes = Codes + base * (K // 4)
    scales = Scales + base * (K // 32)
    groups = values.reshape(32, 32)
    q, d = _hc8_quantize_32(groups)
    words = _word_codes(q, 32).reshape(8, 32)
    index = chunk * 256 + (token[:, None] // 4) * 128 + tl.arange(0, 32)[None, :] * 4 + token[:, None] % 4
    if PDL:
        pdl.launch_dependents()
    tl.store(codes + index, words)
    group = chunk * 4 + tl.arange(0, 4)
    tl.store(scales + group[None, :] * 8 + token[:, None], d.reshape(8, 4))


@triton.jit
def _hc8_dp4a_step(w0, w1, WScales, row, valid_row, lane, chunk, x0, x1, s0, s1, acc, K: tl.constexpr):
    group = row[:, None].to(tl.int64) * (K // 32) + chunk * 8 + (lane[None, :] >> 3)
    d0 = tl.load(WScales + group, valid_row[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
    d1 = tl.load(WScales + group + 4, valid_row[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
    updated = ()
    for t in tl.static_range(len(acc)):
        val = tl.fma(_dp4a(w0, x0[t][None, :], 0).to(tl.float32), d0 * s0[t][None, :], acc[t])
        val = tl.fma(_dp4a(w1, x1[t][None, :], 0).to(tl.float32), d1 * s1[t][None, :], val)
        updated += (val,)
    return updated


@triton.jit
def _hc8_dp4a_quads(
    Codes, Scales, Weight, WScales, Output, base, tokens, out_stride, row, valid_row, lane,
    N: tl.constexpr, K: tl.constexpr, LAYOUT: tl.constexpr, QUAD_ONLY: tl.constexpr, OUT_DTYPE: tl.constexpr,
    LAUNCH_DEP: tl.constexpr = False,
):
    zero = gpu.set_layout(tl.zeros((4, 32), tl.float32), LAYOUT)
    acc = (zero, zero, zero, zero)
    if not QUAD_ONLY:
        acc += (zero, zero, zero, zero)
    w_i32 = Weight.to(tl.pointer_type(tl.int32))
    chunks: tl.constexpr = K // 256
    for chunk in tl.range(chunks, loop_unroll_factor=2):
        ptr0 = Codes + (chunk * 2) * 256 + lane * 4
        ptr1 = Codes + (chunk * 2 + 1) * 256 + lane * 4
        if QUAD_ONLY:
            x0 = _load4_i32(ptr0)
            x1 = _load4_i32(ptr1)
        else:
            x0 = _load4_i32(ptr0) + _load4_i32(ptr0 + 128)
            x1 = _load4_i32(ptr1) + _load4_i32(ptr1 + 128)
        d = Scales + (chunk * 8 + (lane >> 3)) * 8
        s0 = _load4_f32(d)
        s1 = _load4_f32(d + 32)
        if not QUAD_ONLY:
            s0 += _load4_f32(d + 4)
            s1 += _load4_f32(d + 36)
        wptr = w_i32 + row[:, None].to(tl.int64) * (K // 4) + chunk * 64 + lane[None, :]
        w0 = tl.load(wptr, valid_row[:, None], 0, eviction_policy="evict_first")
        w1 = tl.load(wptr + 32, valid_row[:, None], 0, eviction_policy="evict_first")
        acc = _hc8_dp4a_step(w0, w1, WScales, row, valid_row, lane, chunk, x0, x1, s0, s1, acc, K)
    if LAUNCH_DEP:
        pdl.launch_dependents()
    for t in tl.static_range(len(acc)):
        tok = base + t
        if tok < tokens:
            tl.store(Output + tok.to(tl.int64) * out_stride + row, tl.sum(acc[t], 1).to(OUT_DTYPE), valid_row)


@triton.jit
def hc8_q8_dp4a_m8(
    Codes, Scales, Weight, WScales, Output, tokens, out_stride,
    N: tl.constexpr, K: tl.constexpr, WARPS: tl.constexpr, GROUPS: tl.constexpr, OUT_DTYPE: tl.constexpr,
    PDL: tl.constexpr = False,
):
    """Single-launch batch-invariant DP4A projection for q8_0 weights over 1..16 tokens (4 rows/CTA, 0 spill)."""
    tl.static_assert(K % 256 == 0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    row_tile = tl.program_id(0)
    row = row_tile * 4 + gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    valid_row = row < N
    if PDL:
        w_i32 = Weight.to(tl.pointer_type(tl.int32))
        pdl.prefetch_immutable(w_i32 + row.to(tl.int64) * (K // 4), valid_row)
        pdl.wait()
    num_groups = tl.cdiv(tokens, 8) if GROUPS > 1 else 1
    for group in tl.range(0, num_groups):
        base = group * 8
        g_codes = Codes + group * (2 * K)
        g_scales = Scales + group * (K // 4)
        if tokens <= base + 4:
            _hc8_dp4a_quads(
                g_codes, g_scales, Weight, WScales, Output, base, tokens, out_stride,
                row, valid_row, lane, N, K, layout, True, OUT_DTYPE, PDL and (group == num_groups - 1),
            )
        else:
            _hc8_dp4a_quads(
                g_codes, g_scales, Weight, WScales, Output, base, tokens, out_stride,
                row, valid_row, lane, N, K, layout, False, OUT_DTYPE, PDL and (group == num_groups - 1),
            )


@triton.jit
def hc8_q8_pack_prefill(
    X, Weight, WScales, DenseX, ScaleX, DenseW, ScaleW,
    tokens, x_stride, N: tl.constexpr, K: tl.constexpr,
):
    """Pack group-32 q8_0 weights and FP32/BF16 activations into K//2048 INT8 segments."""
    tl.static_assert(K % 2048 == 0)
    segs: tl.constexpr = K // 2048
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    total = N + tokens
    col = tl.arange(0, 2048)
    g64 = tl.arange(0, 64)
    dw_i8 = DenseW.to(tl.pointer_type(tl.int8))
    dx_i8 = DenseX.to(tl.pointer_type(tl.int8))
    for pid in tl.range(base_tid, total, stride):
        if pid < N:
            for s in tl.static_range(segs):
                c = tl.load(Weight + pid.to(tl.int64) * K + s * 2048 + col).to(tl.int8, bitcast=True)
                sc = tl.load(WScales + pid.to(tl.int64) * (K // 32) + s * 64 + g64).to(tl.float32)
                deq = (c.reshape(64, 32).to(tl.float32) * sc[:, None]).reshape(2048)
                amax = tl.max(tl.abs(deq), axis=0)
                seg_sc = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
                q = libdevice.rint(deq * tl.div_rn(1.0, seg_sc)).to(tl.int8)
                tl.store(dw_i8 + pid.to(tl.int64) * K + s * 2048 + col, q)
                tl.store(ScaleW + pid.to(tl.int64) * segs + s, seg_sc)
        else:
            row = pid - N
            for s in tl.static_range(segs):
                v = tl.load(X + row.to(tl.int64) * x_stride + s * 2048 + col).to(tl.float32)
                amax = tl.max(tl.abs(v), axis=0)
                seg_sc = tl.where(amax > 0.0, amax * (1.0 / 127.0), 1.0)
                q = libdevice.rint(v * tl.div_rn(1.0, seg_sc)).to(tl.int8)
                tl.store(dx_i8 + row.to(tl.int64) * K + s * 2048 + col, q)
                tl.store(ScaleX + row.to(tl.int64) * segs + s, seg_sc)


@triton.jit
def hc8_q8_int8_mma(
    DenseX, ScaleX, DenseW, ScaleW, Output,
    tokens, out_stride, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr,
):
    """Persistent INT8 Tensor Core GEMM over K//2048 per-segment scales."""
    tl.static_assert(K % 2048 == 0)
    segs: tl.constexpr = K // 2048
    tiles_m = tl.cdiv(tokens, BM)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    group_m: tl.constexpr = 4
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    dx_i8 = DenseX.to(tl.pointer_type(tl.int8))
    dw_i8 = DenseW.to(tl.pointer_type(tl.int8))
    lanes_k = tl.arange(0, BK)
    for task in tl.range(base_tid, tiles_m * tiles_n, stride):
        first_m = (task // (group_m * tiles_n)) * group_m
        group_rows = tl.minimum(group_m, tiles_m - first_m)
        group_task = task % (group_m * tiles_n)
        m = (first_m + group_task % group_rows) * BM + tl.arange(0, BM)
        n = (group_task // group_rows) * BN + tl.arange(0, BN)
        m_ok = m < tokens
        n_ok = n < N
        acc_f = tl.zeros((BM, BN), tl.float32)
        for s in tl.range(segs):
            acc_i = tl.zeros((BM, BN), tl.int32)
            for blk in tl.range(2048 // BK, num_stages=STAGES):
                k = s * 2048 + blk * BK + lanes_k
                a = tl.load(dx_i8 + m[:, None].to(tl.int64) * K + k[None, :], m_ok[:, None], 0)
                b = tl.load(dw_i8 + n[:, None].to(tl.int64) * K + k[None, :], n_ok[:, None], 0)
                acc_i = tl.dot(a, tl.trans(b), acc_i, out_dtype=tl.int32)
            asc = tl.load(ScaleX + m.to(tl.int64) * segs + s, m_ok, 0.0)
            wsc = tl.load(ScaleW + n.to(tl.int64) * segs + s, n_ok, 0.0)
            acc_f = tl.fma(acc_i.to(tl.float32), asc[:, None] * wsc[None, :], acc_f)
        tl.store(
            Output + m[:, None].to(tl.int64) * out_stride + n[None, :],
            acc_f.to(OUT_DTYPE),
            m_ok[:, None] & n_ok[None, :],
        )
