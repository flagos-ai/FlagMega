# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify hc8 m8."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import _dp4a
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q6_m8 import _shuffle
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load4_f32,
    _load_quad_codes,
    _store_q8_1_m8,
    _store_q8_1_rows_m8,
    _word_codes,
)

from . import pdl


@tr.jit
def _hc8_quantize(value):
    scale = tl.maximum(tl.max(tl.abs(value), 1) / 127.0, 1.0e-12)
    quantized = libdevice.rint(value * tl.div_rn(1.0, scale)[:, None])
    return quantized, scale


@tr.jit
def hc8_inject_norm_q8_m8(streams, residual, injection, affine, updated, norm, codes, scales,
                         EPSILON: tl.constexpr = 1.0e-6, WEIGHT_BIAS: tl.constexpr = 0.0,
                         ROUND_RESIDUAL_PRODUCT: tl.constexpr = False, tokens=8):
    """Inject the residual and publish normalized, interleaved activation blocks."""
    stream = tl.program_id(0)
    token = tl.program_id(1)
    if token >= tokens:
        return
    base = token * 8192 + stream * 2048
    col = tl.arange(0, 2048)
    value = tl.load(streams + base + col, token < tokens, 0).to(tl.float32)
    if residual is not None:
        gate = tl.load(injection + token * 4 + stream, token < tokens, 0)
        delta = tl.load(residual + token * 2048 + col, token < tokens, 0).to(tl.float32)
        if ROUND_RESIDUAL_PRODUCT:
            value = libdevice.add_rn(value, libdevice.mul_rn(gate, delta))
        else:
            value = value + gate * delta
        tl.store(updated + base + col, value, token < tokens)
    weight = tl.load(affine + stream * 2048 + col).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(value * value, 0) / 2048.0 + EPSILON)
    value = (value * inverse) * (weight + WEIGHT_BIAS)
    tl.store(norm + base + col, value, token < tokens)
    q, d = _hc8_quantize(value.reshape(64, 32))
    word = tl.arange(0, 512)
    dst = (stream * 16 + word // 32) * 256 + token % 8 // 4 * 128 + word % 32 * 4 + token % 4
    tl.store(codes + token // 8 * 16384 + dst, _word_codes(q, 64).reshape(512))
    # Keep the HC8 scale at its FP32 reference precision.
    tl.store(scales + (token // 8 * 256 + stream * 64 + tl.arange(0, 64)) * 8 + token % 8, d)


@tr.jit
def _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, chunk, x0, x1, s0, s1, acc, K: tl.constexpr):
    group = row[:, None] * (K // 32) + chunk * 8 + (lane[None, :] >> 3)
    d0 = tl.load(weight_scales + group, eviction_policy="evict_first").to(tl.float32)
    d1 = tl.load(weight_scales + group + 4, eviction_policy="evict_first").to(tl.float32)
    updated = ()
    for t in tl.static_range(len(acc)):
        value = tl.fma(_dp4a(w0, x0[t][None, :], 0).to(tl.float32), d0 * s0[t][None, :], acc[t])
        value = tl.fma(_dp4a(w1, x1[t][None, :], 0).to(tl.float32), d1 * s1[t][None, :], value)
        updated += (value,)
    return updated


@tr.jit
def hc8_down_inject_m8(codes, scales, weight, weight_scales, partials,
                       DIRECT_LOADS: tl.constexpr = False, GROUPS: tl.constexpr = 1, tokens=8,
                       ROW_TILES: tl.constexpr = 0, PDL: tl.constexpr = False):
    """Share the down weights across the token quads and store four split-K partials."""
    warps: tl.constexpr = 2 if DIRECT_LOADS else 4
    unroll: tl.constexpr = 2 if DIRECT_LOADS else 1
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [warps, 1], [1, 0])
    pid = tl.program_id(0)
    if ROW_TILES:
        row_tile = pid % ROW_TILES
        split = pid // ROW_TILES % 4
        group = pid // (4 * ROW_TILES)
    else:
        row_tile = pid
        split = tl.program_id(1)
        group = tl.program_id(2)
    row = row_tile * 4 + gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    pairs = weight.to(tl.pointer_type(tl.uint64))
    if GROUPS > 1:
        if group * 8 >= tokens:
            return
        codes += group * 16384
        scales += group * 2048
        partials += group * 8320
    if PDL:
        pdl.prefetch_immutable(pairs + row * 1024 + split * 256, row < 260)
        pdl.wait()
    # The up projection masks inactive tokens when it publishes its outputs.
    if tokens <= group * 8 + 4:
        _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS,
                        split, row, lane, pairs, layout, unroll, True, PDL)
    else:
        _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS,
                        split, row, lane, pairs, layout, unroll, False, PDL)


@tr.jit
def _hc8_down_quads(codes, scales, weight, weight_scales, partials, DIRECT_LOADS: tl.constexpr,
                    split, row, lane, pairs, layout: tl.constexpr, unroll: tl.constexpr,
                    QUAD_ONLY: tl.constexpr, PDL: tl.constexpr):
    zero = gpu.set_layout(tl.zeros((4, 32), tl.float32), layout)
    acc = (zero, zero, zero, zero)
    if not QUAD_ONLY:
        acc += (zero, zero, zero, zero)
    for i in tl.range(8, loop_unroll_factor=unroll):
        chunk = split * 8 + i
        quad = 0 if QUAD_ONLY else None
        x0 = _load_quad_codes(codes, chunk * 2, lane, quad)
        x1 = _load_quad_codes(codes, chunk * 2 + 1, lane, quad)
        d = scales + (chunk * 8 + (lane >> 3)) * 8
        s0 = _load4_f32(d)
        s1 = _load4_f32(d + 32)
        if not QUAD_ONLY:
            s0 += _load4_f32(d + 4)
            s1 += _load4_f32(d + 36)
        if DIRECT_LOADS:
            ptr = weight.to(tl.pointer_type(tl.int32)) + row[:, None] * 2048 + chunk * 64 + lane[None, :]
            w0 = tl.load(ptr, row[:, None] < 260, 0, eviction_policy="evict_first")
            w1 = tl.load(ptr + 32, row[:, None] < 260, 0, eviction_policy="evict_first")
        else:
            pair = tl.load(pairs + row[:, None] * 1024 + chunk * 32 + lane[None, :],
                           eviction_policy="evict_first")
            lo = pair.to(tl.int32)
            hi = (pair >> 32).to(tl.int32)
            half_lane = lane[None, :] // 2
            even = (lane[None, :] & 1) == 0
            w0 = tl.where(even, _shuffle(lo, half_lane), _shuffle(hi, half_lane)).to(tl.int32)
            w1 = tl.where(even, _shuffle(lo, half_lane + 16), _shuffle(hi, half_lane + 16)).to(tl.int32)
        acc = _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, chunk, x0, x1, s0, s1, acc, 8192)
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(len(acc)):
        tl.store(partials + (split * 8 + t) * 260 + row, tl.sum(acc[t], 1), row < 260 if DIRECT_LOADS else None)


@tr.jit
def _hc8_sum_partials(partials, token, col):
    ptr = partials + token[:, None] * 260 + col[None, :]
    p0 = tl.load(ptr)
    p1 = tl.load(ptr + 8 * 260)
    p2 = tl.load(ptr + 16 * 260)
    p3 = tl.load(ptr + 24 * 260)
    return ((p0 + p1) + (p2 + p3)) * 0.25


@tr.jit
def _split4(value):
    even, odd = tl.split(value.reshape(32, 2, 2))
    v0, v2 = tl.split(even)
    v1, v3 = tl.split(odd)
    return (v0, v1, v2, v3)


@tr.jit
def _split8(value, LAYOUT: tl.constexpr):
    even, odd = tl.split(value.reshape(32, 4, 2))
    e = _split4(even)
    o = _split4(odd)
    result = ()
    for i in tl.static_range(4):
        result += (gpu.set_layout(e[i], LAYOUT), gpu.set_layout(o[i], LAYOUT))
    return result


@tr.jit
def _hc8_up_vectors(value, LANE_LAYOUT: tl.constexpr, ROWS: tl.constexpr):
    groups: tl.constexpr = ROWS * 8
    q, scale = _hc8_quantize(value.reshape(groups, 32))
    words = _word_codes(q, groups).reshape(ROWS, 2, 32).permute(2, 0, 1)
    lo, hi = tl.split(words)
    scales = tl.broadcast_to(scale.reshape(ROWS, 2, 4, 1), (ROWS, 2, 4, 8)).reshape(ROWS, 2, 32)
    d0, d1 = tl.split(scales.permute(2, 0, 1))
    if ROWS == 2:
        vectors = ()
        for v in tl.static_range(4):
            left, right = tl.split((lo, hi, d0, d1)[v])
            vectors += ((gpu.set_layout(left, LANE_LAYOUT), gpu.set_layout(right, LANE_LAYOUT)),)
        return vectors
    elif ROWS == 4:
        vectors = ()
        for v in tl.static_range(4):
            group = _split4((lo, hi, d0, d1)[v].reshape(32, 2, 2))
            vectors += ((gpu.set_layout(group[0], LANE_LAYOUT), gpu.set_layout(group[1], LANE_LAYOUT),
                         gpu.set_layout(group[2], LANE_LAYOUT), gpu.set_layout(group[3], LANE_LAYOUT)),)
        return vectors
    else:
        return _split8(lo, LANE_LAYOUT), _split8(hi, LANE_LAYOUT), _split8(d0, LANE_LAYOUT), _split8(d1, LANE_LAYOUT)


@tr.jit
def _hc8_reduce_exact(dot, COLS: tl.constexpr, LANES: tl.constexpr):
    # Match the 16-lane reduction tree before reducing within eight lanes.
    if LANES == 8:
        a = dot.reshape(COLS, 2, 2, 8).permute(0, 2, 3, 1)
        p0, p1 = tl.split(a)
        a = (p0 + p1).permute(0, 2, 1)
        p0, p1 = tl.split(a)
        dot = p0 + p1
    return tl.sum(dot, 1)


@tr.jit
def _hc8_up_dot(w, weight_scales, norm, col, lane, token_start, x0, x1, s0, s1,
                TILE_N: tl.constexpr, ROWS: tl.constexpr, LAYOUT: tl.constexpr, LANES: tl.constexpr, tokens=8):
    zero = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), LAYOUT)
    empty = ()
    accum = ()
    for _ in tl.static_range(ROWS):
        empty += (zero,)
        accum += ((col * 0).to(tl.float32),)
    unroll: tl.constexpr = 1 if TILE_N == 8 or (ROWS == 2 or ROWS == 4) else 2
    for stream in tl.range(4, loop_unroll_factor=unroll):
        row = col + stream * 2048
        off = row[:, None] * 64 + lane[None, :]
        w0 = tl.load(w + off, eviction_policy="evict_first")
        w1 = tl.load(w + off + 32, eviction_policy="evict_first")
        dot = _hc8_dp4a_chunk(w0, w1, weight_scales, row, lane, 0, x0, x1, s0, s1, empty, 256)
        updated = ()
        for t in tl.static_range(ROWS):
            normalized = tl.load(norm + (token_start + t) * 8192 + row, token_start + t < tokens, 0).to(tl.float32)
            updated += (accum[t] + normalized * tl.sigmoid(_hc8_reduce_exact(dot[t], TILE_N, LANES)),)
        accum = updated
    return accum


@tr.jit
def hc8_up_collapse_m8(partials, weight, weight_scales, norm, head, injection, mixed, taps, tap_idx,
                       NUM_TAPS: tl.constexpr = 5, STREAM_SCALE: tl.constexpr = 0.5,
                       TILE_N: tl.constexpr = 32, q8_codes=None, q8_scales=None, ROWS: tl.constexpr = 8,
                       HALF_WARP: tl.constexpr = False, tokens=8, GROUPS: tl.constexpr = 1, PDL: tl.constexpr = False):
    """Collapse four streams, optionally producing the head from split-K partials."""
    tiles: tl.constexpr = 2048 // TILE_N
    task = tl.program_id(0)
    base = 0
    if GROUPS > 1:
        group = task // (tiles * (8 // ROWS))
        base = group * 8
        task = task % (tiles * (8 // ROWS))
        if partials is not None:
            partials += group * 8320
        if q8_codes is not None:
            q8_codes += group * 4096
            q8_scales += group * 512
    if ROWS == 4:
        pid = task // 2
        token_start = base + task % 2 * ROWS
    else:
        pid = task % tiles
        token_start = base + task // tiles * ROWS
    if token_start >= tokens:
        return
    token = token_start + tl.arange(0, ROWS)
    rank = tl.arange(0, 256)
    head_offsets = token[:, None] * 256 + rank[None, :]
    if PDL:
        columns = pid * TILE_N + tl.arange(0, TILE_N)
        stream0 = weight.to(tl.pointer_type(tl.int32)) + columns * 64
        pdl.prefetch_immutable(stream0)
        pdl.prefetch_immutable(stream0 + 32)
        pdl.wait()
    if partials is None:
        value = tl.load(head + head_offsets, token[:, None] < tokens, 0)
    else:
        down = _hc8_sum_partials(partials, token - base, rank)
        value = down * tl.sigmoid(down)
        if pid == 0:
            tl.store(head + head_offsets, value, token[:, None] < tokens)
            gate = tl.arange(0, 4)
            inject = _hc8_sum_partials(partials, token - base, 256 + gate)
            tl.store(injection + token[:, None] * 4 + gate[None, :], 2.0 * tl.sigmoid(inject),
                     token[:, None] < tokens)
    lanes: tl.constexpr = 8 if ROWS == 4 else (16 if HALF_WARP else 32)
    warps: tl.constexpr = 4 if HALF_WARP else 8
    sub_width: tl.constexpr = 16 if HALF_WARP else 8
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [32 // lanes, lanes], [warps, 1], [1, 0])
    lane_layout: tl.constexpr = gpu.SlicedEncoding(0, layout)
    col = pid * TILE_N + gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), lane_layout)
    x0, x1, s0, s1 = _hc8_up_vectors(value, lane_layout, ROWS)
    w = weight.to(tl.pointer_type(tl.int32))
    if (ROWS == 4 or ROWS == 8) and TILE_N == 32:
        # Retain complete 32-column Q8_1 groups in shared memory for the epilogue.
        staged = gpu.alloc((ROWS * 32,), tl.float32, nv_mma_shared_layout=False)
        shared = gpu.local_ptr(staged, (0,))
        cols = gpu.set_layout(tl.arange(0, sub_width), gpu.SlicedEncoding(1, layout))
        for sub in tl.range(TILE_N // sub_width, loop_unroll_factor=1 if ROWS == 4 else TILE_N // sub_width):
            subcol = pid * TILE_N + sub * sub_width + cols
            values = _hc8_up_dot(w, weight_scales, norm, subcol, lane, token_start,
                                 x0, x1, s0, s1, sub_width, ROWS, layout, lanes, tokens)
            for t in tl.static_range(ROWS):
                tl.store(shared + t * 32 + sub * sub_width + cols, values[t] * STREAM_SCALE)
        tl.debug_barrier()
    else:
        accum = _hc8_up_dot(w, weight_scales, norm, col, lane, token_start,
                            x0, x1, s0, s1, TILE_N, ROWS, layout, lanes, tokens)
    row_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [warps], [0])
    if PDL:
        pdl.launch_dependents()
    for t in tl.static_range(ROWS):
        output_row = token_start + t
        if (ROWS == 4 or ROWS == 8) and TILE_N == 32:
            result = tl.load(shared + t * 32 + gpu.set_layout(tl.arange(0, 32), row_layout))
        else:
            result = accum[t] * STREAM_SCALE
        if mixed is not None:
            tl.store(mixed + output_row * 2048 + col, result, output_row < tokens)
        if q8_codes is not None:
            tl.static_assert(TILE_N == 32)
            values = gpu.set_layout(result, row_layout).reshape(8, 2, 2)
            even, odd = tl.split(values)
            c0, c2 = tl.split(even)
            c1, c3 = tl.split(odd)
            _store_q8_1_m8(c0, c1, c2, c3, q8_codes, q8_scales, output_row - base, pid, 8)
        if taps is not None:
            tl.store(taps + (output_row * NUM_TAPS + tap_idx) * 2048 + col, result.to(tl.bfloat16),
                     (tap_idx >= 0) & (tap_idx < NUM_TAPS) & (output_row < tokens))


@tr.jit
def hc8_up_tc_m8(partials, weight, weight_scales, norm, head, injection, mixed, taps, tap_idx,
                 NUM_TAPS: tl.constexpr = 5, STREAM_SCALE: tl.constexpr = 0.5,
                 TILE_N: tl.constexpr = 32, q8_codes=None, q8_scales=None,
                 tokens=8, GROUPS: tl.constexpr = 1, PDL: tl.constexpr = False):
    """Collapse four streams with INT8 tensor cores and the usual output epilogues."""
    tiles: tl.constexpr = 2048 // TILE_N
    task = tl.program_id(0)
    group_index = task // tiles if GROUPS > 1 else 0
    pid = task % tiles
    base = group_index * 8
    if base >= tokens:
        return
    col = pid * TILE_N + tl.arange(0, TILE_N)
    position = tl.arange(0, 16)
    token = base + position % 8
    live = (position < 8) & (token < tokens)
    k = tl.arange(0, 32)
    if PDL:
        stream0 = weight.to(tl.pointer_type(tl.int32)) + col * 64
        pdl.prefetch_immutable(stream0)
        pdl.prefetch_immutable(stream0 + 32)
        pdl.wait()
    if partials is not None:
        partials += group_index * 8320
        if pid == 0:
            gate = tl.arange(0, 4)
            inject = _hc8_sum_partials(partials, position % 8, 256 + gate)
            tl.store(injection + token[:, None] * 4 + gate[None, :], 2.0 * tl.sigmoid(inject), live[:, None])
    codes = ()
    scales = ()
    for group in tl.static_range(8):
        rank = group * 32 + k
        offset = token[:, None] * 256 + rank[None, :]
        if partials is None:
            value = tl.load(head + offset, live[:, None], 0.0)
        else:
            down = _hc8_sum_partials(partials, position % 8, rank)
            value = tl.where(live[:, None], down * tl.sigmoid(down), 0.0)
            if pid == 0:
                tl.store(head + offset, value, live[:, None])
        code, scale = _hc8_quantize(value)
        codes += (code.to(tl.int8),)
        scales += (scale,)
    accum = tl.zeros((16, TILE_N), tl.float32)
    for stream in tl.range(4, loop_unroll_factor=1):
        row = col + stream * 2048
        logit = tl.zeros((16, TILE_N), tl.float32)
        for group in tl.static_range(8):
            w = tl.load(weight + row[:, None] * 256 + group * 32 + k[None, :],
                        eviction_policy="evict_first").to(tl.int8, bitcast=True)
            s = tl.load(weight_scales + row * 8 + group).to(tl.float32)
            dot = tl.dot(codes[group], tl.trans(w), out_dtype=tl.int32).to(tl.float32)
            logit = tl.fma(dot, scales[group][:, None] * s[None, :], logit)
        x = tl.load(norm + token[:, None] * 8192 + row[None, :], live[:, None], 0).to(tl.float32)
        accum += x * tl.sigmoid(logit)
    result = accum * STREAM_SCALE
    if PDL:
        pdl.launch_dependents()
    if mixed is not None:
        tl.store(mixed + token[:, None] * 2048 + col[None, :], result, live[:, None])
    if taps is not None:
        tl.store(taps + (token[:, None] * NUM_TAPS + tap_idx) * 2048 + col[None, :], result.to(tl.bfloat16),
                 live[:, None] & (tap_idx >= 0) & (tap_idx < NUM_TAPS))
    if q8_codes is not None:
        _store_q8_1_rows_m8(result, q8_codes + group_index * 4096, q8_scales + group_index * 512,
                            position, pid * TILE_N, position < 8, 16, TILE_N)
