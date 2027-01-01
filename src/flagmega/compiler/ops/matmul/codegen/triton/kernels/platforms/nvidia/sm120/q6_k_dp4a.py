# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 batch-invariant Q6_K DP4A projection kernels for small token windows (1..16)."""

from __future__ import annotations

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _dp4a
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl


@tr.jit
def _word_codes(codes, GROUPS: tl.constexpr):
    bytes4 = tl.reshape(codes.to(tl.int32) & 255, (GROUPS, 8, 4)).to(tl.uint32)
    shift = tl.arange(0, 4)[None, None, :] * 8
    return tl.sum(bytes4 << shift, 2).to(tl.int32)


@tr.jit
def _load4_i32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        [ptr],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32),
        is_pure=PURE,
        pack=1,
    )


@tr.jit
def _load_quad_codes(codes, chunk, lane, quad=None):
    ptr = codes + chunk * 256 + lane * 4
    if quad is None:
        return _load4_i32(ptr) + _load4_i32(ptr + 128)
    else:
        return _load4_i32(ptr + quad * 128)


@tr.jit
def _scale_half(word, HALF: tl.constexpr):
    return (word.to(tl.uint32) >> (16 * HALF)).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)


@tr.jit
def _load_quad_scales(scales, group, quad=None):
    ptr = scales.to(tl.pointer_type(tl.int32)) + group * 4
    if quad is None:
        words = _load4_i32(ptr)
    else:
        ptr += quad * 2
        words = tl.load(ptr), tl.load(ptr + 1)
    result = ()
    for t in tl.static_range(2 * len(words)):
        result += (_scale_half(words[t // 2], t % 2),)
    return result


@tr.jit
def q6_k_q8_1_prepare_m8(
    x, codes, scales, tokens, x_stride,
    K: tl.constexpr, GROUPS: tl.constexpr = 1, PDL: tl.constexpr = False,
):
    """Round GGML Q8_1 activations and interleave words by token quad (batch-invariant)."""
    if PDL:
        pdl.wait()
    chunk = tl.program_id(0)
    token = tl.arange(0, 8)
    col = tl.arange(0, 128)
    base = tl.program_id(1) * 8 if GROUPS > 1 else 0
    if GROUPS > 1 and base >= tokens:
        if PDL:
            pdl.launch_dependents()
        return
    values = tl.load(
        x + (base + token[:, None]).to(tl.int64) * x_stride + chunk * 128 + col[None, :],
        base + token[:, None] < tokens,
        0,
    ).to(tl.float32)
    codes += base * (K // 4)
    scales += base * (K // 32)
    groups = values.reshape(32, 32)
    d = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
    q8 = libdevice.round(groups / tl.where(d > 0.0, d, 1.0)[:, None])
    words = _word_codes(q8, 32).reshape(8, 32)
    index = chunk * 256 + (token[:, None] // 4) * 128 + tl.arange(0, 32)[None, :] * 4 + token[:, None] % 4
    if PDL:
        pdl.launch_dependents()
    tl.store(codes + index, words)
    group = chunk * 4 + tl.arange(0, 4)
    tl.store(scales + group[None, :] * 8 + token[:, None], d.reshape(8, 4).to(tl.float16))


@tr.jit
def q6_k_norm_q8_1_prepare(
    x, weight, codes, scales, tokens, x_stride,
    K: tl.constexpr, PAD_K: tl.constexpr, EPS: tl.constexpr, WEIGHT_BIAS: tl.constexpr, PDL: tl.constexpr,
):
    """Normalize and quantize one active row directly into the interleaved Q8_1 layout."""
    if PDL:
        pdl.wait()
    token = tl.program_id(0)
    if token < tokens:
        col = tl.arange(0, PAD_K)
        values = tl.load(x + token.to(tl.int64) * x_stride + col, col < K, 0).to(tl.float32)
        gamma = tl.load(weight + col, col < K, 0).to(tl.float32) + WEIGHT_BIAS
        inv_rms = tl.rsqrt(tl.sum(values * values, 0) * (1.0 / K) + EPS)
        normalized = (values * inv_rms * gamma).to(tl.bfloat16).to(tl.float32)
        groups = normalized.reshape(PAD_K // 32, 32)
        scale = tl.max(tl.abs(groups), 1) * (1.0 / 127.0)
        quantized = libdevice.round(groups / tl.where(scale > 0.0, scale, 1.0)[:, None])
        words = _word_codes(quantized, PAD_K // 32).reshape(PAD_K // 4)
        base = token // 8 * 8
        lane = token % 8
        word = tl.arange(0, PAD_K // 4)
        index = word // 32 * 256 + lane // 4 * 128 + word % 32 * 4 + lane % 4
        group = tl.arange(0, PAD_K // 32)
        if PDL:
            pdl.launch_dependents()
        tl.store(codes + base * (K // 4) + index, words, word < K // 4)
        tl.store(scales + base * (K // 32) + group * 8 + lane, scale.to(tl.float16), group < K // 32)
    elif PDL:
        pdl.launch_dependents()


@tr.jit
def _shuffle(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r",
        [word, lane],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@tr.jit
def _q6_second_word(left, right, lane):
    low_src = tl.where(lane < 20, right, left)
    high_src = tl.where(lane == 20, right, low_src)
    lo = _shuffle(low_src, (lane + 20) & 31)
    hi = _shuffle(high_src, (lane + 21) & 31)
    return (lo >> 16) | (hi << 16)


@tr.jit
def _q6_half_words(low_words, header_words, lane, HALF: tl.constexpr):
    low = _shuffle(low_words, 16 * HALF + (lane & 15))
    high = _shuffle(header_words, 8 * HALF + (lane & 7))
    multiplier = _shuffle(header_words, 16 + 2 * HALF + (lane >> 4))
    low = (low >> ((lane >> 4) * 4)) & 0x0F0F0F0F
    high = ((high >> ((lane >> 3) * 2)) & 0x03030303) << 4
    multiplier = (multiplier >> (((lane >> 2) & 3) * 8)).to(tl.int8).to(tl.int32)
    unsigned = (low | high).to(tl.uint32)
    signed = (((unsigned | 0x80808080) - 0x20202020) ^ 0x80808080).to(tl.int32)
    return signed, multiplier


@tr.jit
def _q6_block_m8(w0, w1, lanes, lane, codes, scales, chunk, acc, quad, SINGLE: tl.constexpr):
    delta = _shuffle(w1, 20).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    lo, s0 = _q6_half_words(w0, w1, lanes, 0)
    hi, s1 = _q6_half_words(w0, w1, lanes, 1)
    if SINGLE:
        word = codes + chunk * 256 + lane * 4
        group = chunk * 4 + (lane >> 3)
        x0 = (tl.load(word, cache_modifier=".ca"),)
        x1 = (tl.load(word + 256, cache_modifier=".ca"),)
        d0 = (tl.load(scales + group * 8).to(tl.float32),)
        d1 = (tl.load(scales + (group + 4) * 8).to(tl.float32),)
    else:
        x0 = _load_quad_codes(codes, chunk, lane, quad)
        x1 = _load_quad_codes(codes, chunk + 1, lane, quad)
        d0 = _load_quad_scales(scales, chunk * 4 + (lane >> 3), quad)
        d1 = _load_quad_scales(scales, chunk * 4 + 4 + (lane >> 3), quad)
    updated = ()
    for t in tl.static_range(len(acc)):
        v0 = libdevice.mul_rn((_dp4a(lo, x0[t][None, :], 0) * s0).to(tl.float32), d0[t][None, :])
        v1 = libdevice.mul_rn((_dp4a(hi, x1[t][None, :], 0) * s1).to(tl.float32), d1[t][None, :])
        updated += (tl.fma(libdevice.add_rn(v0, v1), delta, acc[t]),)
    return updated


@tr.jit
def _q6_dot_m8(
    codes, scales, weight, row, lane, active, K: tl.constexpr,
    TILE_N: tl.constexpr, LAYOUT: tl.constexpr, quad, UNROLL: tl.constexpr,
    EVICTION: tl.constexpr, WAIT: tl.constexpr, SINGLE: tl.constexpr,
):
    lanes = tl.broadcast_to(lane[None, :], (TILE_N, 32))
    base = row[:, None] * (K // 512 * 105) + lane[None, :]
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), LAYOUT)
    if SINGLE:
        acc = (zero,)
    elif quad is None:
        acc = (zero, zero, zero, zero, zero, zero, zero, zero)
    else:
        acc = (zero, zero, zero, zero)
    for pair in tl.range(K // 512, loop_unroll_factor=UNROLL):
        ptr = weight + base + pair * 105
        w0 = tl.load(ptr, active[:, None], 0, eviction_policy=EVICTION)
        w1 = tl.load(ptr + 32, active[:, None], 0, eviction_policy=EVICTION)
        if not WAIT:
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad, SINGLE)
        tail = active[:, None] & (lane[None, :] < 9)
        w2 = tl.load(ptr + 64, active[:, None], 0, eviction_policy=EVICTION)
        w3 = tl.load(ptr + 96, tail, 0, eviction_policy=EVICTION)
        if WAIT:
            pdl.wait()
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad, SINGLE)
        lo = _q6_second_word(w1, w2, lanes)
        hi = _q6_second_word(w2, w3, lanes)
        acc = _q6_block_m8(lo, hi, lanes, lane, codes, scales, pair * 4 + 2, acc, quad, SINGLE)
    output = ()
    for t in tl.static_range(len(acc)):
        output += (tl.sum(acc[t], 1),)
    return output


@tr.jit
def _store_split_1d(
    out0, st0, out1, st1, out2, st2, out3, st3,
    col0, row, tok, val, mask,
    NUM_SPLITS: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, S3: tl.constexpr,
):
    t64 = tok.to(tl.int64)
    if NUM_SPLITS == 1:
        tl.store(out0 + t64 * st0 + row, val, mask)
    elif NUM_SPLITS == 2:
        if col0 < S1:
            tl.store(out0 + t64 * st0 + row, val, mask)
        else:
            tl.store(out1 + t64 * st1 + (row - S1), val, mask)
    elif NUM_SPLITS == 3:
        if col0 < S1:
            tl.store(out0 + t64 * st0 + row, val, mask)
        elif col0 < S2:
            tl.store(out1 + t64 * st1 + (row - S1), val, mask)
        else:
            tl.store(out2 + t64 * st2 + (row - S2), val, mask)
    else:
        if col0 < S1:
            tl.store(out0 + t64 * st0 + row, val, mask)
        elif col0 < S2:
            tl.store(out1 + t64 * st1 + (row - S1), val, mask)
        elif col0 < S3:
            tl.store(out2 + t64 * st2 + (row - S2), val, mask)
        else:
            tl.store(out3 + t64 * st3 + (row - S3), val, mask)


@tr.jit
def _q6_project_quad(
    codes, scales, weight, out, out_stride, col0, row, lane, active, base, tokens, quad,
    K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr, LAYOUT: tl.constexpr,
    UNROLL: tl.constexpr, EVICTION: tl.constexpr, OUT_DTYPE: tl.constexpr, PDL: tl.constexpr,
    PAIRED_SWIGLU: tl.constexpr = False, GATE_FIRST: tl.constexpr = True,
    NUM_SPLITS: tl.constexpr = 1, S1: tl.constexpr = 0, S2: tl.constexpr = 0, S3: tl.constexpr = 0,
    out1=None, st1=0, out2=None, st2=0, out3=None, st3=0,
    residual=None, residual_stride=0, SINGLE: tl.constexpr = False,
):
    vals = _q6_dot_m8(
        codes, scales, weight, row, lane, active, K, TILE_N, LAYOUT, quad, UNROLL, EVICTION, PDL and K == 512, SINGLE,
    )
    if PAIRED_SWIGLU:
        up_vals = _q6_dot_m8(
            codes, scales, weight, row + N, lane, active, K, TILE_N, LAYOUT, quad, UNROLL, EVICTION, False, SINGLE,
        )
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(len(vals)):
        token = t if quad is None else quad * 4 + t
        value = vals[t]
        if PAIRED_SWIGLU:
            gate_v = vals[t] if GATE_FIRST else up_vals[t]
            up_v = up_vals[t] if GATE_FIRST else vals[t]
            value = (gate_v * tl.sigmoid(gate_v)) * up_v
        value = value.to(OUT_DTYPE)
        mask = active & (base + token < tokens)
        if residual is not None:
            tl.static_assert(NUM_SPLITS == 1)
            skip = tl.load(residual + (base + token).to(tl.int64) * residual_stride + row, mask, 0.0)
            value = (value.to(tl.float32) + skip.to(tl.float32)).to(OUT_DTYPE)
        _store_split_1d(
            out, out_stride, out1, st1, out2, st2, out3, st3,
            col0, row, base + token, value, mask,
            NUM_SPLITS, S1, S2, S3,
        )


@tr.jit
def q6_k_dp4a_m8(
    codes, scales, packed, out, tokens, out_stride,
    K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr,
    WARPS: tl.constexpr = 4, GROUPS: tl.constexpr = 1,
    OUT_DTYPE: tl.constexpr = tl.float32, PDL: tl.constexpr = False,
    PAIRED_SWIGLU: tl.constexpr = False, GATE_FIRST: tl.constexpr = True,
    NUM_SPLITS: tl.constexpr = 1, S1: tl.constexpr = 0, S2: tl.constexpr = 0, S3: tl.constexpr = 0,
    out1=None, st1=0, out2=None, st2=0, out3=None, st3=0,
    residual=None, residual_stride=0, SINGLE_ROW: tl.constexpr = False,
):
    """Share each aligned Q6_K tile across up to eight activation rows (batch-invariant)."""
    tl.static_assert(K % 512 == 0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    tile = tl.program_id(0)
    col0 = tile * TILE_N
    row = col0 + gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    weight = packed.to(tl.pointer_type(tl.uint32))
    active = row < N
    if PDL and K > 512:
        first_weight = weight + row * (K // 256 * 210 // 4)
        pdl.prefetch_immutable(first_weight, active)
        pdl.prefetch_immutable(first_weight + 32, active)
        pdl.wait()
    if SINGLE_ROW or tokens == 1:
        _q6_project_quad(
            codes, scales, weight, out, out_stride, col0, row, lane, active, 0, tokens, 0,
            K, N, TILE_N, layout, 2, "evict_first", OUT_DTYPE, PDL, PAIRED_SWIGLU, GATE_FIRST,
            NUM_SPLITS, S1, S2, S3, out1, st1, out2, st2, out3, st3, residual, residual_stride, True,
        )
        return
    UNROLL: tl.constexpr = 1 if K > 2048 else 2
    num_groups = tl.cdiv(tokens, 8) if GROUPS > 1 else 1
    for group in tl.range(0, num_groups):
        base = group * 8
        g_codes = codes + base * (K // 4)
        g_scales = scales + base * (K // 32)
        if tokens <= base + 4:
            _q6_project_quad(
                g_codes, g_scales, weight, out, out_stride, col0, row, lane, active, base, tokens, 0,
                K, N, TILE_N, layout, UNROLL, "evict_first", OUT_DTYPE, PDL and (group == num_groups - 1),
                PAIRED_SWIGLU, GATE_FIRST, NUM_SPLITS, S1, S2, S3, out1, st1, out2, st2, out3, st3,
                residual, residual_stride, False,
            )
        else:
            _q6_project_quad(
                g_codes, g_scales, weight, out, out_stride, col0, row, lane, active, base, tokens, None,
                K, N, TILE_N, layout, UNROLL, "evict_first", OUT_DTYPE, PDL and (group == num_groups - 1),
                PAIRED_SWIGLU, GATE_FIRST, NUM_SPLITS, S1, S2, S3, out1, st1, out2, st2, out3, st3,
                residual, residual_stride, False,
            )
