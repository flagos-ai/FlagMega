# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify q6 m8."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import _dp4a
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load_quad_codes,
    _load_quad_scales,
    _store_q8_1_rows_m8,
    q6_k_q8_1_prepare_m8,
    require_spill_free,
)

from . import pdl


@tr.jit
def _shuffle(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [word, lane], dtype=tl.uint32, is_pure=False, pack=1,
    )


@tr.jit
def _q6_second_word(left, right, lane):
    # The second superblock starts at byte 210, in lane 20 of the second segment.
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
    low = (low >> ((lane >> 4) * 4)) & 0x0f0f0f0f
    high = ((high >> ((lane >> 3) * 2)) & 0x03030303) << 4
    multiplier = (multiplier >> (((lane >> 2) & 3) * 8)).to(tl.int8).to(tl.int32)
    unsigned = (low | high).to(tl.uint32)
    signed = (((unsigned | 0x80808080) - 0x20202020) ^ 0x80808080).to(tl.int32)
    return signed, multiplier


@tr.jit
def _q6_block_m8(w0, w1, lanes, lane, codes, scales, chunk, acc, quad):
    delta = _shuffle(w1, 20).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    lo, s0 = _q6_half_words(w0, w1, lanes, 0)
    hi, s1 = _q6_half_words(w0, w1, lanes, 1)
    x0 = _load_quad_codes(codes, chunk, lane, quad)
    x1 = _load_quad_codes(codes, chunk + 1, lane, quad)
    d0 = _load_quad_scales(scales, chunk * 4 + (lane >> 3), quad)
    d1 = _load_quad_scales(scales, chunk * 4 + 4 + (lane >> 3), quad)
    updated = ()
    for t in tl.static_range(len(acc)):
        v0 = (_dp4a(lo, x0[t][None, :], 0) * s0).to(tl.float32) * d0[t][None, :]
        v1 = (_dp4a(hi, x1[t][None, :], 0) * s1).to(tl.float32) * d1[t][None, :]
        updated += (tl.fma(v0 + v1, delta, acc[t]),)
    return updated


@tr.jit
def _q6_load_pair(weight, offset, active, last, EVICTION: tl.constexpr, CACHE: tl.constexpr):
    # Align to a pair of words even when the 420-byte superblock pair starts
    # on an odd word. The final word may lack a neighbor in its row.
    odd = offset & 1
    vector = tl.load(weight.to(tl.pointer_type(tl.uint64)) + offset // 2,
                     active & ((last == 0) | (odd != 0)), 0, eviction_policy=EVICTION, cache_modifier=CACHE)
    scalar = tl.load(weight + offset, active & last & (odd == 0), 0,
                     eviction_policy=EVICTION, cache_modifier=CACHE)
    return ((vector >> (32 * odd)).to(tl.uint32) | scalar)


@tr.jit
def _q6_dot_m8(codes, scales, weight, row, lane, active, K: tl.constexpr,
                TILE_N: tl.constexpr, LAYOUT: tl.constexpr, quad, UNROLL: tl.constexpr,
                EVICTION: tl.constexpr, CACHE: tl.constexpr, PRELOAD: tl.constexpr, VECTOR: tl.constexpr,
                WAIT: tl.constexpr = False):
    lanes = tl.broadcast_to(lane[None, :], (TILE_N, 32))
    base = row[:, None] * (K // 512 * 105) + lane[None, :]
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), LAYOUT)
    acc = (zero, zero, zero, zero)
    if quad is None:
        acc += (zero, zero, zero, zero)
    if WAIT:
        tl.static_assert(K == 512)
    for pair in tl.range(K // 512, loop_unroll_factor=UNROLL):
        ptr = weight + base + pair * 105
        if VECTOR:
            offset = base + pair * 105
            w0 = _q6_load_pair(weight, offset, active[:, None], False, EVICTION, CACHE)
            w1 = _q6_load_pair(weight, offset + 32, active[:, None], False, EVICTION, CACHE)
        else:
            w0 = tl.load(ptr, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
            w1 = tl.load(ptr + 32, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
        if not PRELOAD and not WAIT:
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad)
        tail = active[:, None] & (lane[None, :] < 9)
        if VECTOR:
            w2 = _q6_load_pair(weight, offset + 64, active[:, None], False, EVICTION, CACHE)
            w3 = _q6_load_pair(weight, offset + 96, tail,
                               (pair == K // 512 - 1) & (lane[None, :] == 8), EVICTION, CACHE)
        else:
            w2 = tl.load(ptr + 64, active[:, None], 0, eviction_policy=EVICTION, cache_modifier=CACHE)
            w3 = tl.load(ptr + 96, tail, 0, eviction_policy=EVICTION, cache_modifier=CACHE)
        if WAIT:
            pdl.wait()
        if PRELOAD or WAIT:
            acc = _q6_block_m8(w0, w1, lanes, lane, codes, scales, pair * 4, acc, quad)
        lo = _q6_second_word(w1, w2, lanes)
        hi = _q6_second_word(w2, w3, lanes)
        acc = _q6_block_m8(lo, hi, lanes, lane, codes, scales, pair * 4 + 2, acc, quad)
    output = ()
    for t in tl.static_range(len(acc)):
        output += (tl.sum(acc[t], 1),)
    return output


@tr.jit
def _store_column_slices(value, token, col, outputs, SPLITS: tl.constexpr, live=True):
    for i in tl.static_range(len(SPLITS)):
        start, end = SPLITS[i]
        tl.store(outputs[i] + token * (end - start) + col - start,
                 value, live & (col >= start) & (col < end))


@tr.jit
def q6_k_dp4a_m8(codes, scales, packed, out, K: tl.constexpr, N: tl.constexpr,
                 PAIRED_SWIGLU: tl.constexpr, TILE_N: tl.constexpr,
                 SPLIT_OUTPUTS=(), SPLITS: tl.constexpr = (), Q8_WORDS=None, Q8_SCALES=None,
                 WARPS: tl.constexpr = 4, TOKEN_QUADS: tl.constexpr = False, tokens=8, GROUPS: tl.constexpr = 1,
                 UNROLL: tl.constexpr = None, EVICTION: tl.constexpr = None,
                 CACHE: tl.constexpr = None, PRELOAD: tl.constexpr = False, VECTOR: tl.constexpr = False,
                 PDL: tl.constexpr = False):
    """Share each aligned Q6_K tile across eight activation rows."""
    tl.static_assert(K % 512 == 0)
    if Q8_WORDS is not None:
        tl.static_assert(PAIRED_SWIGLU and TILE_N % 32 == 0 and N % TILE_N == 0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    task = tl.program_id(0)
    # Split the paired epilogue across two token quads to fill more SMs
    # while keeping each 32-column scale local to its owning CTA.
    base = 0
    if GROUPS > 1:
        tasks: tl.constexpr = tl.cdiv(N, TILE_N) * (2 if TOKEN_QUADS else 1)
        base = task // tasks * 8
        if base >= tokens:
            return
        task = task % tasks
        codes += base * (K // 4)
        scales = scales.to(tl.pointer_type(tl.float16)) + base * (K // 32)
        if Q8_WORDS is not None:
            Q8_WORDS += base * (N // 4)
            Q8_SCALES += base * (N // 32)
    tile = task // 2 if TOKEN_QUADS else task
    quad = task % 2 if TOKEN_QUADS else None
    if TOKEN_QUADS and base + task % 2 * 4 >= tokens:
        return
    row = tile * TILE_N + gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    weight = packed.to(tl.pointer_type(tl.uint32))
    active = row < N
    unroll: tl.constexpr = (2 if Q8_WORDS is None or TOKEN_QUADS else 1) if UNROLL is None else UNROLL
    # FlagTree's nested JIT calls materialize string constants in the callee.
    eviction: tl.constexpr = "evict_first" if EVICTION is None else EVICTION
    cache: tl.constexpr = "" if CACHE is None else CACHE
    if PDL and K > 512:
        first_weight = weight + row * (K // 256 * 210 // 4)
        pdl.prefetch_immutable(first_weight, active)
        pdl.prefetch_immutable(first_weight + 32, active)
        pdl.wait()
    if TOKEN_QUADS:
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, quad,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)
    elif tokens <= base + 4:
        # A short final tile only owns the first interleaved activation quad.
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, 0,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)
    else:
        _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, None,
                         K, N, PAIRED_SWIGLU, TILE_N, SPLIT_OUTPUTS, SPLITS, Q8_WORDS, Q8_SCALES,
                         layout, unroll, eviction, cache, PRELOAD, VECTOR, PDL)


@tr.jit
def _q6_project_quad(codes, scales, weight, out, row, lane, active, tile, base, tokens, quad,
                     K: tl.constexpr, N: tl.constexpr, PAIRED_SWIGLU: tl.constexpr, TILE_N: tl.constexpr,
                     SPLIT_OUTPUTS, SPLITS: tl.constexpr, Q8_WORDS, Q8_SCALES, layout: tl.constexpr,
                     unroll: tl.constexpr, eviction: tl.constexpr, cache: tl.constexpr,
                     PRELOAD: tl.constexpr, VECTOR: tl.constexpr, PDL: tl.constexpr):
    gate = _q6_dot_m8(codes, scales, weight, row, lane, active, K, TILE_N, layout,
                     quad, unroll, eviction, cache, PRELOAD, VECTOR, PDL and K == 512)
    if PAIRED_SWIGLU:
        up = _q6_dot_m8(codes, scales, weight, row + N, lane, active, K, TILE_N, layout,
                       quad, unroll, eviction, cache, PRELOAD, VECTOR)
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(len(gate)):
        token = t if quad is None else quad * 4 + t
        value = gate[t]
        if PAIRED_SWIGLU:
            value = (value * tl.sigmoid(value)) * up[t]
        if out is not None:
            tl.store(out + (base + token) * N + row, value, active & (base + token < tokens))
        _store_column_slices(value, base + token, row, SPLIT_OUTPUTS, SPLITS, base + token < tokens)
        if Q8_WORDS is not None:
            _store_q8_1_rows_m8(value[None, :], Q8_WORDS, Q8_SCALES, tl.full((1,), token, tl.int32),
                               tile * TILE_N, tl.full((1,), base + token < tokens, tl.int1), 1, TILE_N)


def launch_q6_k_m8(x, packed, codes, scales, out, paired_swiglu=False, *, check_spills=False):
    """Project a tile with graph-capture-safe, caller-owned scratch."""
    tokens, k = x.shape
    n = out.shape[1]
    groups = tr.cdiv(tokens, 8)
    tile = 8 if n >= 1024 else 4
    prep = q6_k_q8_1_prepare_m8[(k // 128, groups)](x, codes, scales, k, tokens=tokens, GROUPS=groups)
    project = q6_k_dp4a_m8[(groups * tr.cdiv(n, tile),)](
        codes, scales, packed, out, k, n, paired_swiglu, tile, tokens=tokens, GROUPS=groups,
    )
    if check_spills:
        require_spill_free(prep, project)
    return project
