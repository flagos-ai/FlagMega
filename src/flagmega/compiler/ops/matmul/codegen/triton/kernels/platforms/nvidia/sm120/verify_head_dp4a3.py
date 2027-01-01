# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 lossless DP4A 3+3+2 bit-plane cascade verification head kernels."""

from __future__ import annotations

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _dp4a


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
def _load4_f32(ptr, PURE: tl.constexpr = True):
    return tl.inline_asm_elementwise(
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        [ptr],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=PURE,
        pack=1,
    )

@tr.jit
def _argmax_pair(a_value, a_index, b_value, b_index):
    a_nan = ~(tl.abs(a_value) <= float("inf"))
    b_nan = ~(tl.abs(b_value) <= float("inf"))
    tied = (a_value == b_value) | (a_nan & b_nan)
    choose_a = (a_nan & ~b_nan) | (~b_nan & (a_value > b_value)) | (tied & (a_index < b_index))
    return tl.where(choose_a, a_value, b_value), tl.where(choose_a, a_index, b_index)

@tr.jit
def _head_stat_index(block, token, ROWS: tl.constexpr = 8):
    return (block // 32) * (32 * ROWS) + (token // 4) * 128 + (block % 32) * 4 + token % 4
@tr.jit
def _head_code_index(block, group, token, ROWS: tl.constexpr = 8):
    return ((block // 32) * 8 + group) * (32 * ROWS) + (token // 4) * 128 + (block % 32) * 4 + token % 4

@tr.jit
def prep_x_q8_m8(
    x, codes, stats, screened_count, K: tl.constexpr, tokens=8, THREE_BIT: tl.constexpr = False,
    ROWS: tl.constexpr = 8,
):
    token = tl.program_id(1) * 8 + tl.arange(0, 8)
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
    radius = l1 * (15.5 + pad) + residual * (112.5 + pad) if THREE_BIT else (
        l1 * (7.5 + pad) + residual * (120.5 + pad)
    )
    err6 = l1 * (1.5 + pad) + residual * (126.5 + pad)
    xsum = tl.sum(q, 1) * d
    group = tl.arange(0, 8)
    index = _head_code_index(block[None, :, None], group[None, None, :], token[:, None, None], ROWS)
    tl.store(codes + index, _word_codes(q, 32).reshape(8, 4, 8), token[:, None, None] < ROWS)
    index = _head_stat_index(block[None, :], token[:, None], ROWS)
    stride: tl.constexpr = ROWS * (K // 32)
    tl.store(stats + index, d.reshape(8, 4), token[:, None] < ROWS)
    tl.store(stats + stride + index, (xsum * 7.5).reshape(8, 4), token[:, None] < ROWS)
    tl.store(stats + 2 * stride + index, radius.reshape(8, 4), token[:, None] < ROWS)
    tl.store(stats + 3 * stride + index, xsum.reshape(8, 4), token[:, None] < ROWS)
    tl.store(stats + 4 * stride + index, err6.reshape(8, 4), token[:, None] < ROWS)
    if tl.program_id(0) == 0:
        tl.store(screened_count + token, 0, token < ROWS)

@tr.jit
def _head_word3(h2lo, h2hi, b5, G: tl.constexpr):
    h2 = h2lo if G < 4 else h2hi
    high = ((h2 >> ((G % 4) * 2)) & 0x03030303) << 6
    return high | (((b5 >> G) & 0x01010101) << 5)

@tr.jit
def _head_word4(h2lo, h2hi, b5, b4, G: tl.constexpr):
    return _head_word3(h2lo, h2hi, b5, G) | (((b4 >> G) & 0x01010101) << 4)

@tr.jit
def _load_head3(hi2, b5, off, valid):
    pair = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid, 0, eviction_policy="evict_first")
    third = tl.load(b5 + off, valid, 0, eviction_policy="evict_first")
    return pair.to(tl.uint32), (pair >> 32).to(tl.uint32), third

@tr.jit
def _head_word6(h2lo, h2hi, b5, b4, m2lo, m2hi, G: tl.constexpr):
    m2 = m2lo if G < 4 else m2hi
    mid = ((m2 >> ((G % 4) * 2)) & 0x03030303) << 2
    return _head_word4(h2lo, h2hi, b5, b4, G) | mid

@tr.jit
def _head_screen_block(codes, stats, scale, words, blk, acc, radius, K: tl.constexpr, TOKEN, ROWS: tl.constexpr = 8):
    base = _head_stat_index(blk, TOKEN, ROWS)
    stride: tl.constexpr = ROWS * (K // 32)
    d = tl.load(stats + base)[None, :]
    xsum = tl.load(stats + 3 * stride + base)[None, :]
    error = tl.load(stats + 4 * stride + base)[None, :]
    acc_i = words[0].to(tl.int32) & 0
    for g in tl.static_range(8):
        xq = tl.load(codes + _head_code_index(blk, g, TOKEN, ROWS))[None, :]
        acc_i = _dp4a(words[g].to(tl.int32), xq, acc_i)
    partial = tl.fma(acc_i.to(tl.float32), d, xsum * 1.5)
    return tl.fma(partial, scale, acc), tl.fma(error, tl.abs(scale), radius)

@tr.jit
def _screen_half(
    codes, stats, lo, hi, b5, b4, sc, block, dot, rad,
    K: tl.constexpr, HALF: tl.constexpr, THREE_BIT: tl.constexpr = False, ROWS: tl.constexpr = 8,
):
    zi = lo.to(tl.int32) & 0
    dots = ()
    for _row in tl.static_range(len(dot)):
        dots += (zi,)
    for g in tl.static_range(8):
        word = _head_word3(lo, hi, b5, g) if THREE_BIT else _head_word4(lo, hi, b5, b4, g)
        w = word.to(tl.int32)
        ptr = codes + _head_code_index(block, g, 0, ROWS)
        if HALF == 0 and g < 4:
            x = _load4_i32(ptr)
            for quad in tl.static_range(1, (len(dot) + 3) // 4):
                x += _load4_i32(ptr + quad * 128)
        else:
            x = _load4_i32(ptr, False)
            for quad in tl.static_range(1, (len(dot) + 3) // 4):
                x += _load4_i32(ptr + quad * 128, False)
        updated = ()
        for t in tl.static_range(len(dot)):
            updated += (_dp4a(w, x[t][None, :], dots[t]),)
        dots = updated
    ptr = stats + _head_stat_index(block, 0, ROWS)
    stride: tl.constexpr = ROWS * (K // 32)
    d = _load4_f32(ptr, False)
    for quad in tl.static_range(1, (len(dot) + 3) // 4):
        d += _load4_f32(ptr + quad * 128, False)
    bias_ptr = ptr + (3 if THREE_BIT else 1) * stride
    bias = _load4_f32(bias_ptr, False)
    for quad in tl.static_range(1, (len(dot) + 3) // 4):
        bias += _load4_f32(bias_ptr + quad * 128, False)
    error = _load4_f32(ptr + 2 * stride, False)
    for quad in tl.static_range(1, (len(dot) + 3) // 4):
        error += _load4_f32(ptr + 2 * stride + quad * 128, False)
    updated_dot = ()
    updated_rad = ()
    for t in tl.static_range(len(dot)):
        center = tl.fma(dots[t].to(tl.float32), d[t][None, :], bias[t][None, :] * (15.5 if THREE_BIT else 1.0))
        updated_dot += (tl.fma(sc, center, dot[t]),)
        updated_rad += (tl.fma(tl.abs(sc), error[t][None, :], rad[t]),)
    return updated_dot, updated_rad

@tr.jit
def _load_screen_plane(ptr, HIGH: tl.constexpr):
    if HIGH:
        a, b, c, d = tl.inline_asm_elementwise(
            "{ .reg .b64 next; add.u64 next, $4, 16; "
            "ld.global.cs.v2.u64 {$0, $1}, [$4]; ld.global.cs.v2.u64 {$2, $3}, [next]; }",
            "=l,=l,=l,=l,l", [ptr], dtype=(tl.uint64, tl.uint64, tl.uint64, tl.uint64),
            is_pure=True, pack=1,
        )
    else:
        a, b, c, d = tl.inline_asm_elementwise(
            "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", [ptr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=True, pack=1,
        )
    return a, b, c, d

@tr.jit
def screen4_dp4a_m8(
    codes, stats, hi2, b5, b4, weight_scales, screened_upper, block_best_row,
    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, TILE_N: tl.constexpr,
    WARPS: tl.constexpr = 8, QUAD_ONLY: tl.constexpr = False, VECTOR_LOADS: tl.constexpr = False,
    ROWS: tl.constexpr = 8, ACTIVE_ROWS: tl.constexpr = 0,
):
    layout: tl.constexpr = (
        gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0]) if VECTOR_LOADS
        else gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    )
    group: tl.constexpr = 4 if VECTOR_LOADS else 1
    blocks: tl.constexpr = 32 // group
    rows = gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, blocks), gpu.SlicedEncoding(0, layout))
    zero = gpu.set_layout(tl.zeros((TILE_N, blocks), tl.float32), layout)
    best = gpu.set_layout(tl.full((TILE_N,), -float("inf"), tl.float32), gpu.SlicedEncoding(1, layout))
    best_row = gpu.set_layout(tl.full((TILE_N,), N, tl.int32), gpu.SlicedEncoding(1, layout))
    active: tl.constexpr = ACTIVE_ROWS or (4 if QUAD_ONLY else ROWS)
    best_dots, best_rows = (), ()
    for _row in tl.static_range(active):
        best_dots += (best,)
        best_rows += (best_row,)
    pid = tl.program_id(0)
    rows_per_cta: tl.constexpr = tl.cdiv(N, CTAS)
    limit = tl.minimum((pid + 1) * rows_per_cta, N)
    for start in tl.range(pid * rows_per_cta, limit, TILE_N, disable_licm=True):
        row = start + rows
        valid = row < limit
        dot = ()
        for _row in tl.static_range(active):
            dot += (zero,)
        rad = dot
        for half in tl.static_range(K // 1024):
            first = half * 32 + lane * group
            base = tl.where(valid, row, 0)[:, None] * (K // 32) + first[None, :]
            high = hi2.to(tl.pointer_type(tl.uint64)) + base
            if VECTOR_LOADS:
                pairs = _load_screen_plane(high, True)
                b5_words = _load_screen_plane(b5 + base, False)
                b4_words = _load_screen_plane(b4 + base, False)
            else:
                pairs = (tl.load(high, valid[:, None], 0, eviction_policy="evict_first"),)
                b5_words = (tl.load(b5 + base, valid[:, None], 0, eviction_policy="evict_first"),)
                b4_words = (tl.load(b4 + base, valid[:, None], 0, eviction_policy="evict_first"),)
            if VECTOR_LOADS:
                for block in tl.range(0, group, loop_unroll_factor=1):
                    pair = tl.where(block < 2, tl.where(block == 0, pairs[0], pairs[1]),
                                    tl.where(block == 2, pairs[2], pairs[3]))
                    word5 = tl.where(block < 2, tl.where(block == 0, b5_words[0], b5_words[1]),
                                     tl.where(block == 2, b5_words[2], b5_words[3]))
                    word4 = tl.where(block < 2, tl.where(block == 0, b4_words[0], b4_words[1]),
                                     tl.where(block == 2, b4_words[2], b4_words[3]))
                    sc = tl.load(weight_scales + base + block, valid[:, None], 0.0).to(tl.float32)
                    lo, hi = pair.to(tl.uint32), (pair >> 32).to(tl.uint32)
                    dot, rad = _screen_half(
                        codes, stats, lo, hi, word5, word4, sc, first + block, dot, rad, K, half, ROWS=ROWS,
                    )
            else:
                sc = tl.load(weight_scales + base, valid[:, None], 0.0, eviction_policy="evict_first").to(tl.float32)
                lo, hi = pairs[0].to(tl.uint32), (pairs[0] >> 32).to(tl.uint32)
                dot, rad = _screen_half(
                    codes, stats, lo, hi, b5_words[0], b4_words[0], sc, first, dot, rad, K, half, ROWS=ROWS,
                )
        next_dots = ()
        next_rows = ()
        for t in tl.static_range(active):
            center = tl.sum(dot[t], 1)
            upper = center + tl.sum(rad[t], 1) + 1.0e-5
            upper = tl.where(tl.abs(upper) < float("inf"), upper, float("inf"))
            if screened_upper.dtype.element_ty == tl.float16:
                upper = tl.inline_asm_elementwise(
                    "cvt.rp.f16.f32 $0, $1;", "=h,f", [upper], dtype=tl.float16, is_pure=True, pack=1,
                )
            tl.store(screened_upper + t * N + row, upper, valid)
            better = valid & (center < float("inf")) & (center > best_dots[t])
            next_dots += (tl.where(better, center, best_dots[t]),)
            next_rows += (tl.where(better, row, best_rows[t]),)
        best_dots = next_dots
        best_rows = next_rows
    for t in tl.static_range(active):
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
    high = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid, 0, eviction_policy="evict_first")
    lo, hi = high.to(tl.uint32), (high >> 32).to(tl.uint32)
    b5word = tl.load(b5 + off, valid, 0, eviction_policy="evict_first")
    b4word = tl.load(b4 + off, valid, 0, eviction_policy="evict_first")
    mid = tl.load(mid2.to(tl.pointer_type(tl.uint64)) + off, valid, 0, eviction_policy="evict_first")
    mlo, mhi = mid.to(tl.uint32), (mid >> 32).to(tl.uint32)
    words = ()
    for g in tl.static_range(8):
        words += (_head_word6(lo, hi, b5word, b4word, mlo, mhi, g),)
    return words

@tr.jit
def tighten6_from4_dp4a_m8(
    codes, stats, hi2, b5, b4, mid2, weight_scales,
    candidates, count, upper, threshold, N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr,
    ROWS: tl.constexpr = 8,
):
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
            acc, rad = _head_screen_block(codes, stats, sc, words, blk, acc, rad, K, token, ROWS)
        dot = tl.sum(acc, 1)
        err = tl.sum(rad, 1) + 1.0e-5
        bound = dot + err
        tl.store(upper + token * N + pos, bound, valid)
        lower = dot - err
        safe = valid & (tl.abs(lower) < float("inf")) & (tl.abs(bound) < float("inf"))
        best_lower = tl.maximum(best_lower, tl.max(tl.where(safe, lower, -float("inf")), 0))
    tl.atomic_max(threshold + token, best_lower, best_lower > -float("inf"), sem="relaxed")

@tr.jit
def _exact_head_dot(
    x, hi2, b5, b4, mid2, lo2, weight_scales, row, valid,
    K: tl.constexpr, LAYOUT: tl.constexpr, X_ALIGNED: tl.constexpr,
):
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, LAYOUT))
    acc = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
    for half in tl.static_range(K // 1024):
        block = lane + half * 32
        off = row[:, None] * (K // 32) + block[None, :]
        scale = tl.load(weight_scales + off, valid[:, None], 0.0).to(tl.float32)
        words = _head_load6(hi2, b5, b4, mid2, off, valid[:, None])
        low = tl.load(lo2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0, eviction_policy="evict_first")
        low0, low1 = low.to(tl.uint32), (low >> 32).to(tl.uint32)
        dot = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
        for g in tl.static_range(8):
            low = low0 if g < 4 else low1
            word = words[g] | ((low >> ((g % 4) * 2)) & 0x03030303)
            if X_ALIGNED:
                values = _load4_f32(x + block * 32 + g * 4)
            else:
                values = ()
                for byte in tl.static_range(4):
                    values += (tl.load(x + block * 32 + g * 4 + byte).to(tl.float32),)
            for byte in tl.static_range(4):
                w = (word >> (byte * 8)).to(tl.int8).to(tl.float32)
                dot = tl.fma(w, values[byte][None, :], dot)
        acc = tl.fma(scale, dot, acc)
    return tl.sum(acc, 1)

@tr.jit
def preseed_exact_m8(
    x, hi2, b5, b4, mid2, lo2, weight_scales, block_best_row, seeds,
    partial_value, partial_row, N: tl.constexpr, K: tl.constexpr,
    BLOCKS: tl.constexpr, SEEDS: tl.constexpr, CTAS: tl.constexpr,
    STRIDE: tl.constexpr, X_ALIGNED: tl.constexpr,
):
    """Evaluate the coarse block winners and any in-range caller seeds."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    best_value = -float("inf")
    best_row = N
    for step in range(tl.cdiv(BLOCKS + SEEDS, CTAS * 8)):
        pos = (step * CTAS + cta) * 8 + iota
        row = tl.load(block_best_row + token * BLOCKS + pos, pos < BLOCKS, N)
        if SEEDS > 0:
            seed = tl.load(seeds + token * SEEDS + pos - BLOCKS, (pos >= BLOCKS) & (pos < BLOCKS + SEEDS), N)
            row = tl.where(pos < BLOCKS, row, seed)
        valid = (row >= 0) & (row < N)
        if tl.sum(valid.to(tl.int32), 0) > 0:
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, valid, K, layout, X_ALIGNED,
            )
            finite = valid & (tl.abs(score) < float("inf"))
            value, index = tl.reduce(
                (tl.where(finite, score, -float("inf")), tl.where(finite, row, N)), 0, _argmax_pair,
            )
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    tl.store(partial_value + token * STRIDE + cta, best_value)
    tl.store(partial_row + token * STRIDE + cta, best_row)

@tr.jit
def reduce_head_seed_m8(
    partial_value, partial_row, threshold, seed_best_value, seed_best_row,
    CTAS: tl.constexpr, STRIDE: tl.constexpr,
):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    tl.store(threshold + token, value)
    tl.store(seed_best_value + token, value)
    tl.store(seed_best_row + token, row)

@tr.jit
def exact_refine_argmax_m8(
    x, hi2, b5, b4, mid2, lo2, weight_scales,
    candidates, count, upper, threshold, partial_value, partial_row, partial_count,
    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, STRIDE: tl.constexpr,
    X_ALIGNED: tl.constexpr,
):
    """Filter and score surviving rows, sharing large lists across CTAs."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    total = tl.load(count + token)
    cutoff = tl.load(threshold + token)
    best_value = -float("inf")
    best_row = N
    survivors = 0
    scan_tile: tl.constexpr = 32
    scan_lane = tl.arange(0, scan_tile)
    for batch in range(cta * scan_tile, total, CTAS * scan_tile):
        scan_pos = batch + scan_lane
        scan_bound = tl.load(upper + token * N + scan_pos, scan_pos < total, -float("inf"))
        scan_keep = (scan_pos < total) & ((scan_bound >= cutoff) | ~(tl.abs(scan_bound) < float("inf")))
        bitmap = tl.sum(tl.where(scan_keep, 1 << scan_lane, 0).to(tl.uint32), 0)
        kept = tl.sum(scan_keep.to(tl.int32), 0)
        survivors += kept
        for start in range(0, kept, 4):
            rank = start + iota
            offset = tl.inline_asm_elementwise(
                "fns.b32 $0, $1, 0, $2;", "=r,r,r", [bitmap, rank + 1], dtype=tl.int32, is_pure=True, pack=1,
            )
            active = rank < kept
            row = tl.load(candidates + token * N + batch + offset, active, N)
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, active, K, layout, X_ALIGNED,
            )
            value, index = tl.reduce((tl.where(active, score, -float("inf")), row), 0, _argmax_pair)
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    pos = token * STRIDE + cta
    tl.store(partial_value + pos, best_value)
    tl.store(partial_row + pos, best_row)
    tl.store(partial_count + token * CTAS + cta, survivors)

@tr.jit
def reduce_head_result_m8(
    partial_value, partial_row, partial_count, seed_best_value, seed_best_row,
    final_count, result, CTAS: tl.constexpr, STRIDE: tl.constexpr,
):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    _, row = _argmax_pair(tl.load(seed_best_value + token), tl.load(seed_best_row + token), value, row)
    tl.store(result + token, row)
    tl.store(final_count + token, tl.sum(tl.load(partial_count + token * CTAS + tl.arange(0, CTAS)), 0))

@tr.jit
def materialize_head_logits(x, hi2, b5, b4, mid2, lo2, scales, out, N: tl.constexpr, K: tl.constexpr):
    """Evaluate exact FP32 logits for one row from dp4a_3_3_2 bit-plane storage."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = tl.program_id(0) * 8 + gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    valid = row < N
    score = _exact_head_dot(x, hi2, b5, b4, mid2, lo2, scales, row, valid, K, layout, True)
    tl.store(out + row, score, valid)

@tr.jit
def dp4a3_head_matmul_tile(
    x_ptr, packed_u8_ptr, scales_ptr, out_ptr,
    tokens, x_stride, out_stride,
    N: tl.constexpr, K: tl.constexpr, OUT_DTYPE: tl.constexpr,
):
    """Exact dp4a_3_3_2 bit-plane matmul for in-graph prefill/decode LM head."""
    blocks: tl.constexpr = (N * K) // 32
    base_i32 = packed_u8_ptr.to(tl.pointer_type(tl.int32))
    hi2 = base_i32
    b5 = base_i32 + 2 * blocks
    b4 = base_i32 + 3 * blocks
    mid2 = base_i32 + 4 * blocks
    lo2 = base_i32 + 6 * blocks
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row_off = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    tiles_n: tl.constexpr = tr.cdiv(N, 8)
    tid = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    for task in tl.range(tid, tokens * tiles_n, stride):
        tok = task // tiles_n
        pn = task % tiles_n
        row = pn * 8 + row_off
        valid = row < N
        score = _exact_head_dot(
            x_ptr + tok.to(tl.int64) * x_stride, hi2, b5, b4, mid2, lo2, scales_ptr, row, valid, K, layout,
            x_ptr.dtype.element_ty == tl.float32,
        )
        tl.store(out_ptr + tok.to(tl.int64) * out_stride + row, score.to(OUT_DTYPE), valid)
