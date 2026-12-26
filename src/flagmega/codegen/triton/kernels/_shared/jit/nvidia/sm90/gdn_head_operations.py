# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 head projection, normalization and recurrent update helpers."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _flagmega_iq4_xs_packets(word):
    """Decode four low and four high IQ4_XS nibbles into two i8x4 packets."""
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 indices, sel, lo, hi, first, second;
        and.b32 sel, $2, 0x88888888;
        shr.u32 sel, sel, 1;
        or.b32 sel, sel, 0x32103210;
        and.b32 indices, $2, 0x7777;
        prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, indices;
        prmt.b32 hi, 0x26190d01, 0x71594535, indices;
        prmt.b32 first, lo, hi, sel;
        shr.u32 indices, $2, 16;
        and.b32 indices, indices, 0x7777;
        shr.u32 sel, sel, 16;
        prmt.b32 lo, 0xbfad9881, 0xf6eaddcf, indices;
        prmt.b32 hi, 0x26190d01, 0x71594535, indices;
        prmt.b32 second, lo, hi, sel;
        prmt.b32 $0, first, second, 0x6420;
        prmt.b32 $1, first, second, 0x7531;
        }""",
        constraints="=r,=r,r", args=[word], dtype=(tl.int32, tl.int32),
        is_pure=True, pack=1,
    )

@triton.jit
def _project_groups(weight, head, groups, words, low, high, activation_scale):
    row = weight.to(tl.pointer_type(tl.uint32)) + head * 272
    block = groups // 8 * 34
    within = groups % 8
    header = tl.load(row + block)
    scales = tl.load(row + block + 1)
    multiplier = (((scales >> (4 * within)) & 15)
                  | (((header >> (16 + 2 * within)) & 3) << 4)).to(tl.int32) - 32
    weight_scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    packed = tl.load(row + (block + 2 + 4 * within)[:, None] + words[None, :])
    w_low, w_high = _flagmega_iq4_xs_packets(packed)
    dot = tl.inline_asm_elementwise(
        "{ .reg .s32 t; dp4a.s32.s32 t, $1, $2, 0; dp4a.s32.s32 $0, $3, $4, t; }",
        constraints="=r,r,r,r,r", args=[w_low, low, w_high, high],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    return (tl.sum(dot, 1) * multiplier).to(tl.float32) * (weight_scale * activation_scale)

@triton.jit
def _gates(projection, b, a, a_log, bias, head, WARPS: tl.constexpr):
    # A word holds four consecutive low-nibble codes and four high-nibble
    # codes 16 activation positions later. Each lane owns both packets.
    byte_layout: tl.constexpr = tle.gpu.BlockEncoding(
        [8 // WARPS, 1, 4], [8, 4, 1], [WARPS, 1, 1], [2, 1, 0])
    word_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, byte_layout)
    groups = tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(1, word_layout))
    words = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(0, word_layout))
    group_words = groups[:, None] * 32 + words[None, :] * 4
    bytes = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(
        0, tle.gpu.SlicedEncoding(0, byte_layout)))
    offsets = group_words[:, :, None] + bytes[None, None, :]
    low_values = tl.load(projection + offsets)
    high_values = tl.load(projection + offsets + 16)
    maximum = tl.max(tl.max(tl.maximum(tl.abs(low_values), tl.abs(high_values)), 2), 1)
    scale = maximum * (1.0 / 127.0)
    divisor = tl.where(scale > 0.0, scale, 1.0)[:, None, None]
    low_bytes = libdevice.round(low_values / divisor).to(tl.int32) & 255
    high_bytes = libdevice.round(high_values / divisor).to(tl.int32) & 255
    shifts = 8 * bytes[None, None, :]
    low = tl.sum(low_bytes << shifts, 2)
    high = tl.sum(high_bytes << shifts, 2)
    scale = scale.to(tl.float16).to(tl.float32)

    b_groups = _project_groups(b, head, groups, words, low, high, scale)
    a_groups = _project_groups(a, head, groups, words, low, high, scale)
    if WARPS == 1:
        beta_input = tl.sum(b_groups, 0)
        decay_input = tl.sum(a_groups, 0)
    else:
        # The group layout assigns contiguous batches of groups to each
        # warp. Reduce those batches before exchanging the two warp totals.
        partial_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, tle.gpu.BlockEncoding(
            [1, 8 // WARPS, 1], [1, 8, 4], [WARPS, 1, 1], [2, 1, 0]))
        b_groups = tle.gpu.set_layout(b_groups.reshape(WARPS, 64 // WARPS), partial_layout)
        a_groups = tle.gpu.set_layout(a_groups.reshape(WARPS, 64 // WARPS), partial_layout)
        b_partial = tl.sum(b_groups, 1)
        a_partial = tl.sum(a_groups, 1)
        warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, partial_layout))
        shared = tle.gpu.alloc((2 * WARPS,), tl.float32)
        tl.store(tle.gpu.local_ptr(shared, (warp,)), b_partial)
        tl.store(tle.gpu.local_ptr(shared, (warp + WARPS,)), a_partial)
        tl.debug_barrier()
        beta_input = 0.0
        decay_input = 0.0
        for i in tl.static_range(WARPS):
            beta_input += tl.load(tle.gpu.local_ptr(shared, (i,)))
            decay_input += tl.load(tle.gpu.local_ptr(shared, (i + WARPS,)))
    exponent = decay_input + tl.load(bias + head)
    softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
    return tl.sigmoid(beta_input), libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)

@triton.jit
def _decode_projection_chunk(weight, head, k, PROJ_K: tl.constexpr):
    base = head * (PROJ_K // 256 * 136) + k // 256 * 136
    inside = k % 256
    group = inside // 32
    lane = inside % 32
    d = tl.load(weight.to(tl.pointer_type(tl.float16)) + base // 2).to(tl.float32)
    sl = tl.load(weight + base + 4 + group // 2)
    sh = tl.load(weight.to(tl.pointer_type(tl.uint16)) + (base + 2) // 2)
    sc = ((sl >> ((group % 2) * 4)) & 15) | (((sh >> (group * 2)) & 3) * 16)
    packed = tl.load(weight + base + 8 + group * 16 + lane % 16)
    code = tl.where(lane < 16, packed & 15, packed >> 4)
    cv = tl.where(
        code == 0, -127.0, tl.where(
        code == 1, -104.0, tl.where(
        code == 2, -83.0, tl.where(
        code == 3, -65.0, tl.where(
        code == 4, -49.0, tl.where(
        code == 5, -35.0, tl.where(
        code == 6, -22.0, tl.where(
        code == 7, -10.0, tl.where(
        code == 8, 1.0, tl.where(
        code == 9, 13.0, tl.where(
        code == 10, 25.0, tl.where(
        code == 11, 38.0, tl.where(
        code == 12, 53.0, tl.where(
        code == 13, 69.0, tl.where(
        code == 14, 89.0, 113.0)))))))))))))))
    return d * (sc.to(tl.float32) - 32.0) * cv

@triton.jit
def _gates_ordered(projection, b, a, a_log, bias, head, WARPS: tl.constexpr, PROJ_K: tl.constexpr = 2048):
    # The FP32 reference accumulates sequential 128-element chunk sums.
    # Replicate this reduction per warp to preserve the chunk boundaries
    # without sharing intermediate gate values across warps.
    lane_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, tle.gpu.BlockEncoding(
        [1, 1], [1, 32], [WARPS, 1], [1, 0]))
    lanes = tle.gpu.set_layout(tl.arange(0, 128), lane_layout)
    beta_input = 0.0
    decay_input = 0.0
    for start in range(0, PROJ_K, 128):
        k = start + lanes
        values = tl.load(projection + k).reshape(4, 32)
        scale = tl.max(tl.abs(values), 1) * (1.0 / 127.0)
        inv_divisor = tl.where(scale > 0.0, tl.div_rn(1.0, scale), 0.0)
        rounded = libdevice.round(values * inv_divisor[:, None])
        dequant = (rounded * scale.to(tl.float16).to(tl.float32)[:, None]).reshape(128)
        dequant = tle.gpu.set_layout(dequant, lane_layout)
        beta_input += tl.sum(_decode_projection_chunk(b, head, k, PROJ_K) * dequant, 0)
        decay_input += tl.sum(_decode_projection_chunk(a, head, k, PROJ_K) * dequant, 0)
    exponent = decay_input + tl.load(bias + head)
    softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
    return tl.sigmoid(beta_input), libdevice.exp(-libdevice.exp(tl.load(a_log + head)) * softplus)

@triton.jit
def _normalize_qk(values, EPS: tl.constexpr):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 ss, term, inv;
        mul.rn.f32 ss, $4, $4;
        mul.rn.f32 term, $5, $5;
        add.rn.f32 ss, ss, term;
        mul.rn.f32 term, $6, $6;
        add.rn.f32 ss, ss, term;
        mul.rn.f32 term, $7, $7;
        add.rn.f32 ss, ss, term;
        shfl.sync.bfly.b32 term, ss, 16, 31, -1;
        add.rn.f32 ss, ss, term;
        shfl.sync.bfly.b32 term, ss, 8, 31, -1;
        add.rn.f32 ss, ss, term;
        shfl.sync.bfly.b32 term, ss, 4, 31, -1;
        add.rn.f32 ss, ss, term;
        shfl.sync.bfly.b32 term, ss, 2, 31, -1;
        add.rn.f32 ss, ss, term;
        shfl.sync.bfly.b32 term, ss, 1, 31, -1;
        add.rn.f32 ss, ss, term;
        add.rn.f32 ss, ss, $8;
        rsqrt.approx.ftz.f32 inv, ss;
        mul.rn.f32 $0, $4, inv;
        mul.rn.f32 $1, $5, inv;
        mul.rn.f32 $2, $6, inv;
        mul.rn.f32 $3, $7, inv;
        }""",
        constraints="=f,=f,=f,=f,f,f,f,f,f,f,f,f",
        args=[values, tl.full(values.shape, EPS, tl.float32)], dtype=tl.float32,
        is_pure=True, pack=4,
    )

@triton.jit
def _normalize_qk_exact(values, EPS: tl.constexpr):
    ss = tl.sum(values * values, 0)
    return tl.div_rn(values, tl.sqrt(ss + EPS))

@triton.jit
def _recur(qkv, projection, b, a, a_log, bias, state, head, first,
           ROWS: tl.constexpr, WARPS: tl.constexpr, QK_EPS: tl.constexpr, V3: tl.constexpr = False,
                              KEY_HEADS: tl.constexpr = 16, VALUE_HEADS: tl.constexpr = 32,
                              KEY_DIM: tl.constexpr = 128, VALUE_DIM: tl.constexpr = 128,
                              PROJ_K: tl.constexpr = 2048):
    state_layout: tl.constexpr = tle.gpu.BlockEncoding([ROWS // WARPS, 4], [1, 32], [WARPS, 1], [1, 0])
    rows = tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, state_layout))
    keys = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, state_layout))
    state_ptr = state + (first + rows[:, None]) * KEY_DIM + keys[None, :]
    if V3:
        old_state = tl.load(state_ptr)
    query_ptr = qkv + head % KEY_HEADS * KEY_DIM + keys
    query = tl.load(query_ptr)
    key = tl.load(query_ptr + KEY_HEADS * KEY_DIM)
    value = tl.load(qkv + 2 * KEY_HEADS * KEY_DIM + first + rows)
    if V3 or KEY_DIM != 128:
        query = _normalize_qk_exact(query, QK_EPS) * (KEY_DIM ** -0.5)
        key = _normalize_qk_exact(key, QK_EPS)
    else:
        query = _normalize_qk(query, QK_EPS) * (KEY_DIM ** -0.5)
        key = _normalize_qk(key, QK_EPS)
    if V3 or PROJ_K != 2048:
        beta, decay = _gates_ordered(projection, b, a, a_log, bias, head, WARPS, PROJ_K)
    else:
        beta, decay = _gates(projection, b, a, a_log, bias, head, WARPS)
    if not V3:
        old_state = tl.load(state_ptr)
    decayed = old_state * decay
    delta = (value - tl.sum(decayed * key[None, :], 1)) * beta
    updated = decayed + delta[:, None] * key[None, :]
    tl.store(state_ptr, updated)
    return rows, tl.sum(updated * query[None, :], 1)
