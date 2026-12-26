# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify head screen m8."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import _argmax_pair, _dp4a
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load4_f32,
    _load4_i32,
    _word_codes,
)


def head_plane_views(packed):
    """View the existing dp4a_3_3_2 byte stream as its five word planes."""
    import torch

    if packed.ndim != 2 or packed.dtype != torch.uint8 or packed.shape[1] % 32 or not packed.is_contiguous():
        raise ValueError("expected contiguous UINT8 storage with complete 32-code blocks")
    blocks = packed.numel() // 32
    return packed.view(-1).view(torch.int32).split((2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks))


@tr.jit
def _head_stat_index(block, token):
    return (block // 32) * 256 + (token // 4) * 128 + (block % 32) * 4 + token % 4


@tr.jit
def _head_code_index(block, group, token):
    return ((block // 32) * 8 + group) * 256 + (token // 4) * 128 + (block % 32) * 4 + token % 4


@tr.jit
def prep_x_q8_m8(x, codes, stats, screened_count, K: tl.constexpr, tokens=8):
    """Quantize all eight tokens and compute the four-bit and six-bit bound statistics."""
    token = tl.arange(0, 8)
    block = tl.program_id(0) * 4 + tl.arange(0, 4)
    lane = tl.arange(0, 32)
    pos = token[:, None, None] * K + block[None, :, None] * 32 + lane[None, None, :]
    value = tl.load(x + pos, token[:, None, None] < tokens, 0).to(tl.float32).reshape(32, 32)
    amax = tl.max(tl.abs(value), 1)
    d = amax / 127.0
    inv = tl.div_rn(127.0, tl.where(amax > 0.0, amax, 1.0))
    q = tl.minimum(tl.maximum(libdevice.rint(value * inv[:, None]), -127.0), 127.0)
    l1 = tl.sum(tl.abs(value), 1)
    residual = tl.sum(tl.abs(value - q * d[:, None]), 1)
    pad: tl.constexpr = 512.0 * K * 2.0**-23
    err4 = l1 * (7.5 + pad) + residual * (120.5 + pad)
    err6 = l1 * (1.5 + pad) + residual * (126.5 + pad)
    xsum = tl.sum(q, 1) * d
    group = tl.arange(0, 8)
    index = _head_code_index(block[None, :, None], group[None, None, :], token[:, None, None])
    tl.store(codes + index, _word_codes(q, 32).reshape(8, 4, 8))
    index = _head_stat_index(block[None, :], token[:, None])
    stride: tl.constexpr = 8 * (K // 32)
    tl.store(stats + index, d.reshape(8, 4))
    tl.store(stats + stride + index, (xsum * 7.5).reshape(8, 4))
    tl.store(stats + 2 * stride + index, err4.reshape(8, 4))
    tl.store(stats + 3 * stride + index, xsum.reshape(8, 4))
    tl.store(stats + 4 * stride + index, err6.reshape(8, 4))
    if tl.program_id(0) == 0:
        tl.store(screened_count + token, 0)


@tr.jit
def _head_word4(h2lo, h2hi, b5, b4, G: tl.constexpr):
    h2 = h2lo if G < 4 else h2hi
    high = ((h2 >> ((G % 4) * 2)) & 0x03030303) << 6
    return high | (((b5 >> G) & 0x01010101) << 5) | (((b4 >> G) & 0x01010101) << 4)


@tr.jit
def _head_word6(h2lo, h2hi, b5, b4, m2lo, m2hi, G: tl.constexpr):
    m2 = m2lo if G < 4 else m2hi
    mid = ((m2 >> ((G % 4) * 2)) & 0x03030303) << 2
    return _head_word4(h2lo, h2hi, b5, b4, G) | mid


@tr.jit
def _head_screen_block(codes, stats, scale, words, blk, acc, radius, K: tl.constexpr,
                       TOKEN):
    base = _head_stat_index(blk, TOKEN)
    stride: tl.constexpr = 8 * (K // 32)
    d = tl.load(stats + base)[None, :]
    xsum = tl.load(stats + 3 * stride + base)[None, :]
    error = tl.load(stats + 4 * stride + base)[None, :]
    acc_i = words[0].to(tl.int32) & 0
    for g in tl.static_range(8):
        xq = tl.load(codes + _head_code_index(blk, g, TOKEN))[None, :]
        acc_i = _dp4a(words[g].to(tl.int32), xq, acc_i)
    partial = tl.fma(acc_i.to(tl.float32), d, xsum * 1.5)
    return tl.fma(partial, scale, acc), tl.fma(error, tl.abs(scale), radius)


@tr.jit
def _screen4_half(codes, stats, lo, hi, b5, b4, sc, block, dot, rad, K: tl.constexpr, HALF: tl.constexpr):
    zi = lo.to(tl.int32) & 0
    dots = (zi, zi, zi, zi)
    if len(dot) == 8:
        dots += (zi, zi, zi, zi)
    for g in tl.static_range(8):
        w = _head_word4(lo, hi, b5, b4, g).to(tl.int32)
        ptr = codes + _head_code_index(block, g, 0)
        # Retain one group of activation vectors in registers and reload the rest from cache.
        if HALF == 0 and g < 4:
            x = _load4_i32(ptr)
            if len(dot) == 8:
                x += _load4_i32(ptr + 128)
        else:
            x = _load4_i32(ptr, False)
            if len(dot) == 8:
                x += _load4_i32(ptr + 128, False)
        updated = ()
        for t in tl.static_range(len(dot)):
            updated += (_dp4a(w, x[t][None, :], dots[t]),)
        dots = updated
    ptr = stats + _head_stat_index(block, 0)
    stride: tl.constexpr = 8 * (K // 32)
    d = _load4_f32(ptr, False)
    if len(dot) == 8:
        d += _load4_f32(ptr + 128, False)
    ptr += stride
    bias = _load4_f32(ptr, False)
    if len(dot) == 8:
        bias += _load4_f32(ptr + 128, False)
    ptr += stride
    error = _load4_f32(ptr, False)
    if len(dot) == 8:
        error += _load4_f32(ptr + 128, False)
    updated_dot = ()
    updated_rad = ()
    for t in tl.static_range(len(dot)):
        center = tl.fma(dots[t].to(tl.float32), d[t][None, :], bias[t][None, :])
        updated_dot += (tl.fma(sc, center, dot[t]),)
        updated_rad += (tl.fma(tl.abs(sc), error[t][None, :], rad[t]),)
    return updated_dot, updated_rad


@tr.jit
def _prefetch_head_plane(ptr, active, BYTES: tl.constexpr):
    tl.inline_asm_elementwise(
        "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p cp.async.bulk.prefetch.L2.global [$1], $3; mov.u32 $0, 0; }",
        "=r,l,r,n", [ptr, active.to(tl.int32), BYTES], dtype=tl.int32, is_pure=False, pack=1,
    )


@tr.jit
def screen4_dp4a_m8(codes, stats, hi2, b5, b4, weight_scales, screened_upper, block_best_row,
                    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, TILE_N: tl.constexpr, PREFETCH: tl.constexpr,
                    WARPS: tl.constexpr = 8, QUAD_ONLY: tl.constexpr = False):
    """Publish conservative upper bounds and seed rows from the four-bit centers."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    rows = gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
    best = gpu.set_layout(tl.full((TILE_N,), -float("inf"), tl.float32), gpu.SlicedEncoding(1, layout))
    best_row = gpu.set_layout(tl.full((TILE_N,), N, tl.int32), gpu.SlicedEncoding(1, layout))
    best_dots = (best, best, best, best)
    best_rows = (best_row, best_row, best_row, best_row)
    if not QUAD_ONLY:
        best_dots += (best, best, best, best)
        best_rows += (best_row, best_row, best_row, best_row)
    pid = tl.program_id(0)
    rows_per_cta: tl.constexpr = tl.cdiv(N, CTAS)
    limit = tl.minimum((pid + 1) * rows_per_cta, N)
    for start in tl.range(pid * rows_per_cta, limit, TILE_N, disable_licm=True):
        row = start + rows
        valid = row < limit
        if PREFETCH:
            ahead = row + 4 * TILE_N
            prefetch = (ahead[:, None] < limit) & (lane[None, :] == 0)
            off_ahead = ahead[:, None] * (K // 32) + lane[None, :]
            _prefetch_head_plane(hi2.to(tl.pointer_type(tl.uint64)) + off_ahead, prefetch, K // 4)
            _prefetch_head_plane(b5 + off_ahead, prefetch, K // 8)
            _prefetch_head_plane(b4 + off_ahead, prefetch, K // 8)
            _prefetch_head_plane(weight_scales + off_ahead, prefetch, K // 16)
        dot = (zero, zero, zero, zero)
        if not QUAD_ONLY:
            dot += (zero, zero, zero, zero)
        rad = dot
        for half in tl.static_range(K // 1024):
            blk = half * 32 + lane
            off = row[:, None] * (K // 32) + blk[None, :]
            sc = tl.load(weight_scales + off, valid[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
            pair = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0,
                           eviction_policy="evict_first")
            lo, hi = pair.to(tl.uint32), (pair >> 32).to(tl.uint32)
            word5 = tl.load(b5 + off, valid[:, None], 0, eviction_policy="evict_first")
            word4 = tl.load(b4 + off, valid[:, None], 0, eviction_policy="evict_first")
            dot, rad = _screen4_half(codes, stats, lo, hi, word5, word4, sc, blk, dot, rad, K, half)
        next_dots = ()
        next_rows = ()
        for t in tl.static_range(4 if QUAD_ONLY else 8):
            center = tl.sum(dot[t], 1)
            upper = center + tl.sum(rad[t], 1) + 1.0e-5
            upper = tl.where(tl.abs(upper) < float("inf"), upper, float("inf"))
            if screened_upper.dtype.element_ty == tl.float16:
                # Rounding toward +infinity preserves the bound for either sign.
                upper = tl.inline_asm_elementwise(
                    "cvt.rp.f16.f32 $0, $1;", "=h,f", [upper], dtype=tl.float16, is_pure=True, pack=1,
                )
            tl.store(screened_upper + t * N + row, upper, valid)
            better = valid & (center < float("inf")) & (center > best_dots[t])
            next_dots += (tl.where(better, center, best_dots[t]),)
            next_rows += (tl.where(better, row, best_rows[t]),)
        best_dots = next_dots
        best_rows = next_rows
    for t in tl.static_range(4 if QUAD_ONLY else 8):
        _, row = tl.reduce((best_dots[t], best_rows[t]), 0, _argmax_pair)
        tl.store(block_best_row + t * CTAS + pid, row)


@tr.jit
def compact_screen4_m8(screened_upper, threshold, candidates, count, N: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    cutoff = tl.load(threshold + token)
    upper = tl.load(screened_upper + token * N + row, row < N, -float("inf")).to(tl.float32)
    keep = (row < N) & (upper >= cutoff)
    kept = tl.sum(keep.to(tl.int32), 0)
    if kept > 0:
        slot = tl.atomic_add(count + token, kept, sem="relaxed")
        rank = tl.cumsum(keep.to(tl.int32), 0) - 1
        tl.store(candidates + token * N + slot + rank, row, keep)


@tr.jit
def _head_load6(hi2, b5, b4, mid2, off, valid):
    high = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid, 0)
    lo, hi = high.to(tl.uint32), (high >> 32).to(tl.uint32)
    b5word = tl.load(b5 + off, valid, 0)
    b4word = tl.load(b4 + off, valid, 0)
    mid = tl.load(mid2.to(tl.pointer_type(tl.uint64)) + off, valid, 0)
    mlo, mhi = mid.to(tl.uint32), (mid >> 32).to(tl.uint32)
    words = ()
    for g in tl.static_range(8):
        words += (_head_word6(lo, hi, b5word, b4word, mlo, mhi, g),)
    return words


@tr.jit
def tighten6_from4_dp4a_m8(codes, stats, hi2, b5, b4, mid2, weight_scales,
                                candidates, count, upper, threshold, N: tl.constexpr, K: tl.constexpr,
                                CTAS: tl.constexpr):
    """Compute 6-bit bounds on the compact list and publish the maximum lower bound."""
    token = tl.program_id(1)
    total = tl.load(count + token)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    iota = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    best_lower = -float("inf")
    for start in range(tl.program_id(0) * 8, total, CTAS * 8):
        pos = start + iota
        valid = pos < total
        row = tl.load(candidates + token * N + pos, valid, 0)
        acc = gpu.set_layout(tl.zeros((8, 32), tl.float32), layout)
        rad = acc
        for half in tl.static_range(K // 1024):
            blk = half * 32 + lane
            off = row[:, None] * (K // 32) + blk[None, :]
            sc = tl.load(weight_scales + off, valid[:, None], 0.0).to(tl.float32)
            words = _head_load6(hi2, b5, b4, mid2, off, valid[:, None])
            acc, rad = _head_screen_block(codes, stats, sc, words, blk, acc, rad, K, token)
        dot = tl.sum(acc, 1)
        err = tl.sum(rad, 1) + 1.0e-5
        bound = dot + err
        tl.store(upper + token * N + pos, bound, valid)
        lower = dot - err
        safe = valid & (tl.abs(lower) < float("inf")) & (tl.abs(bound) < float("inf"))
        best_lower = tl.maximum(best_lower, tl.max(tl.where(safe, lower, -float("inf")), 0))
    tl.atomic_max(threshold + token, best_lower, best_lower > -float("inf"), sem="relaxed")
