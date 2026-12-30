# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 two-launch fused GDN (conv + gate + state update + RMSNorm-SiLU + Q8_1)."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _iq4_dp4a
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_packets,
    _iq4_quantize_four,
    _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.q8 import (
    _iq4_global_q8_half,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair,
)


@triton.jit
def _conv_weights(weight, channel, DTYPE: tl.constexpr):
    taps = weight + channel * 4
    w0 = tl.load(taps).to(DTYPE).to(tl.float32)
    w1 = tl.load(taps + 1).to(DTYPE).to(tl.float32)
    w2 = tl.load(taps + 2).to(DTYPE).to(tl.float32)
    w3 = tl.load(taps + 3).to(DTYPE).to(tl.float32)
    return w0, w1, w2, w3


@triton.jit
def _conv_sample(
    h0, h1, h2, x, w0, w1, w2, w3,
    DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
):
    if ROUND_PRODUCTS:
        p0 = (h0 * w0).to(DTYPE).to(tl.float32)
        p1 = (h1 * w1).to(DTYPE).to(tl.float32)
        p2 = (h2 * w2).to(DTYPE).to(tl.float32)
        p3 = (x * w3).to(DTYPE).to(tl.float32)
        value = p3 + p0 + p1 + p2 if CURRENT_FIRST else p0 + p1 + p2 + p3
    else:
        if CURRENT_FIRST:
            value = tl.fma(h2, w2, tl.fma(h1, w1, tl.fma(h0, w0, x * w3)))
        else:
            value = tl.fma(x, w3, tl.fma(h2, w2, tl.fma(h1, w1, h0 * w0)))
    if ROUND_BEFORE_ACTIVATION:
        value = value.to(DTYPE).to(tl.float32)
    return (value * tl.sigmoid(value)).to(DTYPE).to(tl.float32)


@triton.jit
def _compute_ab_gate(
    a, b, dt, a_log_val,
    GATE_DTYPE: tl.constexpr,
    ROUND_PROJECTIONS: tl.constexpr,
    ROUND_BETA: tl.constexpr,
):
    if ROUND_PROJECTIONS:
        a = a.to(GATE_DTYPE).to(tl.float32)
        b = b.to(GATE_DTYPE).to(tl.float32)
    rate = tl.sigmoid(b)
    if ROUND_BETA:
        rate = rate.to(GATE_DTYPE).to(tl.float32)
    v = a + dt
    sp = tl.where(v > 20.0, v, libdevice.log1p(libdevice.exp(v)))
    factor = -libdevice.exp(a_log_val)
    decay = libdevice.exp(sp * factor)
    return rate, decay


@triton.jit
def _iq4_ab_dot_q8(
    act_packed,
    act_scales,
    wb,
    wa,
    dt_bias,
    a_log,
    beta_out,
    gate_out,
    head,
    HIDDEN_K: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    ROWS: tl.constexpr,
    WARPS: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
    ROUND_BETA: tl.constexpr,
):
    """Project b and a gates for one value head across ROWS using hoisted IQ4-ordered Q8_1."""
    tl.static_assert(HIDDEN_K % 512 == 0)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    part = lane & 15
    blocks: tl.constexpr = HIDDEN_K // 256
    pairs: tl.constexpr = HIDDEN_K // 512
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    zero = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)

    acc_b = ()
    acc_a = ()
    for _m in tl.static_range(ROWS):
        acc_b += (zero,)
        acc_a += (zero,)

    num_iters: tl.constexpr = (pairs + WARPS - 1) // WARPS
    for it in tl.range(num_iters, loop_unroll_factor=1):
        pair = it * WARPS + warp
        active = pair < pairs
        safe_pair = tl.minimum(pair, pairs - 1)
        grp_in_blk = part >> 1
        group = (safe_pair * 2 + (lane >> 4)) * 8 + grp_in_blk

        bs0, bs1, bw0, bw1 = _iq4_fetch_pair(wb, head, lane, safe_pair, blocks, 8, True, active)
        b_delta = bs0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        b_sc = (((bs1 >> (grp_in_blk * 4)) & 15) | (((bs0 >> (16 + grp_in_blk * 2)) & 3) << 4)).to(tl.int32) - 32
        b_ws = tl.where(active, b_delta * b_sc.to(tl.float32), 0.0)
        bq0, bq2 = _iq4_packets(bw0, tables[0], tables[1], tables[2], tables[3])
        bq1, bq3 = _iq4_packets(bw1, tables[0], tables[1], tables[2], tables[3])
        nb = ()
        for m in tl.static_range(ROWS):
            x0, x1, x2, x3 = _iq4_global_q8_half(act_packed + m * PACKED_ROW_STRIDE, group, part & 1)
            act_scale = tl.load(act_scales + m * SCALES_ROW_STRIDE + group)
            dot_b = _iq4_dp4a(bq3, x3, _iq4_dp4a(bq2, x2, _iq4_dp4a(bq1, x1, _iq4_dp4a(bq0, x0, 0))))
            nb += (acc_b[m] + b_ws * (dot_b.to(tl.float32) * act_scale),)
        acc_b = nb

        as0, as1, aw0, aw1 = _iq4_fetch_pair(wa, head, lane, safe_pair, blocks, 8, True, active)
        a_delta = as0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        a_sc = (((as1 >> (grp_in_blk * 4)) & 15) | (((as0 >> (16 + grp_in_blk * 2)) & 3) << 4)).to(tl.int32) - 32
        a_ws = tl.where(active, a_delta * a_sc.to(tl.float32), 0.0)
        aq0, aq2 = _iq4_packets(aw0, tables[0], tables[1], tables[2], tables[3])
        aq1, aq3 = _iq4_packets(aw1, tables[0], tables[1], tables[2], tables[3])
        na = ()
        for m in tl.static_range(ROWS):
            x0, x1, x2, x3 = _iq4_global_q8_half(act_packed + m * PACKED_ROW_STRIDE, group, part & 1)
            act_scale = tl.load(act_scales + m * SCALES_ROW_STRIDE + group)
            dot_a = _iq4_dp4a(aq3, x3, _iq4_dp4a(aq2, x2, _iq4_dp4a(aq1, x1, _iq4_dp4a(aq0, x0, 0))))
            na += (acc_a[m] + a_ws * (dot_a.to(tl.float32) * act_scale),)
        acc_a = na

    smem = tle.gpu.alloc((128,), tl.float32, layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    sbase = tle.gpu.local_ptr(smem, (0,))
    for m in tl.static_range(ROWS):
        bm, am = acc_b[m], acc_a[m]
        for shift in tl.static_range(5):
            bm += _iq4_xor(bm, 16 >> shift)
            am += _iq4_xor(am, 16 >> shift)
        tl.store(sbase + m * 8 + warp + lane * 0, bm, lane == 0)
        tl.store(sbase + m * 8 + 4 + warp + lane * 0, am, lane == 0)
    tl.debug_barrier()
    dt = tl.load(dt_bias + head).to(tl.float32)
    a_log_val = tl.load(a_log + head).to(tl.float32)
    row_layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
    r_idx = tle.gpu.set_layout(tl.arange(0, 32 * WARPS), row_layout)
    if tl.max((r_idx < ROWS).to(tl.int32), axis=0) > 0:
        rm = tl.minimum(r_idx, ROWS - 1)
        rb = (
            tl.load(sbase + rm * 8) + tl.load(sbase + rm * 8 + 1)
            + tl.load(sbase + rm * 8 + 2) + tl.load(sbase + rm * 8 + 3)
        )
        ra = (
            tl.load(sbase + rm * 8 + 4) + tl.load(sbase + rm * 8 + 5)
            + tl.load(sbase + rm * 8 + 6) + tl.load(sbase + rm * 8 + 7)
        )
        rate, decay = _compute_ab_gate(ra, rb, dt, a_log_val, tl.bfloat16, True, ROUND_BETA)
        tl.store(beta_out + rm * NUM_VALUE_HEADS + head, rate, r_idx < ROWS, eviction_policy="evict_last")
        tl.store(gate_out + rm * NUM_VALUE_HEADS + head, decay, r_idx < ROWS, eviction_policy="evict_last")


@triton.jit
def gdn_prep_fused_q8_kernel(
    conv_state,
    conv_state_out,
    qkv,
    conv_weight,
    normalized_qkv,
    act_packed,
    act_scales,
    b_weight_or_in,
    a_weight_or_in,
    dt_bias,
    a_log,
    beta_out,
    gate_out,
    done,
    FUSED_AB_Q8: tl.constexpr,
    HIST_VECTOR_LANES: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
    QK_NORM_ADD: tl.constexpr,
    QK_NORM_EPS: tl.constexpr,
    ROUND_BETA: tl.constexpr,
    CONV_CHANNELS: tl.constexpr,
    HIDDEN_K: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    KEY_DIM: tl.constexpr,
    ROWS: tl.constexpr,
    PREP_NUM_WARPS: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
    QKV_ROW_STRIDE: tl.constexpr,
    CONV_HEADS_PER_CTA: tl.constexpr = 1,
):
    """Phase 1: compute depthwise conv + QK L2 norm + gate beta/decay + zero head barriers."""
    pid = tl.program_id(0)
    if pid < NUM_VALUE_HEADS:
        tl.store(done + pid, 0)
        if FUSED_AB_Q8:
            _iq4_ab_dot_q8(
                act_packed, act_scales, b_weight_or_in, a_weight_or_in,
                dt_bias, a_log, beta_out, gate_out, pid,
                HIDDEN_K, NUM_VALUE_HEADS, ROWS, PREP_NUM_WARPS,
                PACKED_ROW_STRIDE, SCALES_ROW_STRIDE, ROUND_BETA,
            )
        else:
            dt = tl.load(dt_bias + pid).to(tl.float32)
            a_log_val = tl.load(a_log + pid).to(tl.float32)
            for m in tl.static_range(ROWS):
                b = tl.load(b_weight_or_in + m * NUM_VALUE_HEADS + pid).to(tl.float32)
                a = tl.load(a_weight_or_in + m * NUM_VALUE_HEADS + pid).to(tl.float32)
                rate, decay = _compute_ab_gate(a, b, dt, a_log_val, tl.bfloat16, False, ROUND_BETA)
                tl.store(beta_out + m * NUM_VALUE_HEADS + pid, rate)
                tl.store(gate_out + m * NUM_VALUE_HEADS + pid, decay)
        return

    first_head = (pid - NUM_VALUE_HEADS) * CONV_HEADS_PER_CTA
    dtype: tl.constexpr = qkv.dtype.element_ty
    q_scale: tl.constexpr = KEY_DIM ** -0.5
    if CONV_HEADS_PER_CTA == 4 and PREP_NUM_WARPS == 4:
        layout4: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [4, 1], [1, 0])
        warp = tle.gpu.set_layout(tl.arange(0, 4), tle.gpu.SlicedEncoding(1, layout4))[:, None]
        col = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, layout4))[None, :]
        head_id = first_head + warp
        channel = head_id * KEY_DIM + col
        w0, w1, w2, w3 = _conv_weights(conv_weight, channel, dtype)
        if HIST_VECTOR_LANES == 8:
            hist4 = (channel // 8) * 24 + (channel % 8)
            step4: tl.constexpr = 8
        else:
            hist4 = channel * 3
            step4: tl.constexpr = 1
        h0 = tl.load(conv_state + hist4).to(tl.float32)
        h1 = tl.load(conv_state + hist4 + step4).to(tl.float32)
        h2 = tl.load(conv_state + hist4 + 2 * step4).to(tl.float32)
        for m in tl.static_range(ROWS):
            x = tl.load(qkv + m * QKV_ROW_STRIDE + channel).to(tl.float32)
            value = _conv_sample(
                h0, h1, h2, x, w0, w1, w2, w3, dtype,
                ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
            )
            if first_head < 2 * NUM_KEY_HEADS:
                ss = tl.sum(value * value, axis=1)[:, None]
                normed = (
                    value * tl.rsqrt(ss + QK_NORM_EPS)
                    if QK_NORM_ADD else value / tl.maximum(tl.sqrt(ss), QK_NORM_EPS)
                )
                normed = tl.where(head_id < NUM_KEY_HEADS, normed * q_scale, normed)
                value = tl.where(head_id < 2 * NUM_KEY_HEADS, normed, value)
            tl.store(normalized_qkv + m * CONV_CHANNELS + channel, value, eviction_policy="evict_last")
            h0, h1, h2 = h1, h2, x
        tl.store(conv_state_out + hist4, h0)
        tl.store(conv_state_out + hist4 + step4, h1)
        tl.store(conv_state_out + hist4 + 2 * step4, h2)
        return

    head = first_head
    layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [PREP_NUM_WARPS], [0])
    channel = head * KEY_DIM + tle.gpu.set_layout(tl.arange(0, KEY_DIM), layout)
    w0, w1, w2, w3 = _conv_weights(conv_weight, channel, dtype)
    if HIST_VECTOR_LANES == 8:
        hist = (channel // 8) * 24 + (channel % 8)
        step: tl.constexpr = 8
    else:
        hist = channel * 3
        step: tl.constexpr = 1
    h0 = tl.load(conv_state + hist).to(tl.float32)
    h1 = tl.load(conv_state + hist + step).to(tl.float32)
    h2 = tl.load(conv_state + hist + 2 * step).to(tl.float32)
    for m in tl.static_range(ROWS):
        x = tl.load(qkv + m * QKV_ROW_STRIDE + channel).to(tl.float32)
        value = _conv_sample(
            h0, h1, h2, x, w0, w1, w2, w3, dtype,
            ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
        )
        if head < 2 * NUM_KEY_HEADS:
            ss = tl.sum(value * value, axis=0)
            value = value * tl.rsqrt(ss + QK_NORM_EPS) if QK_NORM_ADD else value / tl.maximum(tl.sqrt(ss), QK_NORM_EPS)
            if head < NUM_KEY_HEADS:
                value = value * q_scale
        tl.store(normalized_qkv + m * CONV_CHANNELS + channel, value, eviction_policy="evict_last")
        h0, h1, h2 = h1, h2, x
    tl.store(conv_state_out + hist, h0)
    tl.store(conv_state_out + hist + step, h1)
    tl.store(conv_state_out + hist + 2 * step, h2)


@triton.jit
def gdn_core_fused_q8_kernel(
    normalized_qkv,
    beta,
    gate,
    rec_state,
    rec_state_out,
    core_scratch,
    done,
    z,
    norm_weight,
    packed_out,
    scales_out,
    TILE_V: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    EPS: tl.constexpr,
    TILED_HEADS: tl.constexpr,
    ROUND_CORE: tl.constexpr,
    SIGMOID_ONLY: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    NUM_KEY_HEADS: tl.constexpr,
    NUM_VALUE_HEADS: tl.constexpr,
    KEY_DIM: tl.constexpr,
    VALUE_DIM: tl.constexpr,
    CONV_CHANNELS: tl.constexpr,
    ROWS: tl.constexpr,
    Z_ROW_STRIDE: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
):
    """Phase 2: register-resident GDN recurrence + per-head RMSNorm*SiLU(z) + IQ4-ordered Q8_1."""
    tl.static_assert(KEY_DIM == 128 and VALUE_DIM % TILE_V == 0 and VALUE_DIM % 32 == 0)
    head = tl.program_id(0)
    v_tile = tl.program_id(1)
    q_head = head % NUM_KEY_HEADS if TILED_HEADS else head // (NUM_VALUE_HEADS // NUM_KEY_HEADS)

    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [1, 32], [NUM_WARPS, 1], [1, 0])
    k = tle.gpu.set_layout(tl.arange(0, KEY_DIM), tle.gpu.SlicedEncoding(0, layout))
    row = tle.gpu.set_layout(v_tile * TILE_V + tl.arange(0, TILE_V), tle.gpu.SlicedEncoding(1, layout))
    state_off = (head * VALUE_DIM + row[:, None]) * KEY_DIM + k[None, :]
    s = tl.load(rec_state + state_off, eviction_policy="evict_first").to(tl.float32)

    q_base = q_head * KEY_DIM
    k_base = (NUM_KEY_HEADS + q_head) * KEY_DIM
    v_base = 2 * NUM_KEY_HEADS * KEY_DIM + head * VALUE_DIM
    v_total: tl.constexpr = NUM_VALUE_HEADS * VALUE_DIM
    for m in tl.static_range(ROWS):
        conv_m = normalized_qkv + m * CONV_CHANNELS
        q_vec = tl.load(conv_m + q_base + k, eviction_policy="evict_last").to(tl.float32)
        k_vec = tl.load(conv_m + k_base + k, eviction_policy="evict_last").to(tl.float32)
        v_vec = tl.load(conv_m + v_base + row, eviction_policy="evict_last").to(tl.float32)
        g_val = tl.load(gate + m * NUM_VALUE_HEADS + head).to(tl.float32)
        b_val = tl.load(beta + m * NUM_VALUE_HEADS + head).to(tl.float32)
        s = s * g_val
        pred = tl.sum(s * k_vec[None, :], axis=1)
        delta = (v_vec - pred) * b_val
        s = s + delta[:, None] * k_vec[None, :]
        core = tl.sum(s * q_vec[None, :], axis=1)
        if ROUND_CORE:
            core = core.to(tl.bfloat16).to(tl.float32)
        tl.store(core_scratch + m * v_total + head * VALUE_DIM + row, core, cache_modifier=".cg")

    tl.store(rec_state_out + state_off, s, eviction_policy="evict_first")

    tl.debug_barrier()
    old_count = tl.atomic_add(done + head, 1, sem="acq_rel", scope="gpu")
    if old_count == (VALUE_DIM // TILE_V) - 1:
        tl.store(done + head, 0)
        q_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [NUM_WARPS, 1], [1, 0])
        slots: tl.constexpr = 4 * NUM_WARPS
        groups_per_head: tl.constexpr = VALUE_DIM // 32
        group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, q_layout))[:, None]
        lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, q_layout))[None, :]
        valid = group_local < groups_per_head
        elem_off = group_local * 32 + lane * 4
        w0 = tl.load(norm_weight + elem_off, valid, 0.0).to(tl.float32)
        w1 = tl.load(norm_weight + elem_off + 1, valid, 0.0).to(tl.float32)
        w2 = tl.load(norm_weight + elem_off + 2, valid, 0.0).to(tl.float32)
        w3 = tl.load(norm_weight + elem_off + 3, valid, 0.0).to(tl.float32)
        for m in tl.static_range(ROWS):
            sc_base = core_scratch + m * v_total + head * VALUE_DIM + elem_off
            a = tl.load(sc_base, valid, 0.0, cache_modifier=".cg").to(tl.float32)
            b = tl.load(sc_base + 1, valid, 0.0, cache_modifier=".cg").to(tl.float32)
            c = tl.load(sc_base + 2, valid, 0.0, cache_modifier=".cg").to(tl.float32)
            d = tl.load(sc_base + 3, valid, 0.0, cache_modifier=".cg").to(tl.float32)
            sq = tl.where(valid, a * a + b * b + c * c + d * d, 0.0)
            inv = tl.rsqrt(tl.sum(tl.sum(sq, axis=1), axis=0) / float(VALUE_DIM) + EPS)
            z_base = z + m * Z_ROW_STRIDE + head * VALUE_DIM + elem_off
            z0 = tl.load(z_base, valid, 0.0).to(tl.float32)
            z1 = tl.load(z_base + 1, valid, 0.0).to(tl.float32)
            z2 = tl.load(z_base + 2, valid, 0.0).to(tl.float32)
            z3 = tl.load(z_base + 3, valid, 0.0).to(tl.float32)
            if SIGMOID_ONLY:
                g0, g1 = tl.sigmoid(z0), tl.sigmoid(z1)
                g2, g3 = tl.sigmoid(z2), tl.sigmoid(z3)
            else:
                g0, g1 = z0 * tl.sigmoid(z0), z1 * tl.sigmoid(z1)
                g2, g3 = z2 * tl.sigmoid(z2), z3 * tl.sigmoid(z3)
            y0 = (a * inv * w0 * g0).to(tl.bfloat16).to(tl.float32)
            y1 = (b * inv * w1 * g1).to(tl.bfloat16).to(tl.float32)
            y2 = (c * inv * w2 * g2).to(tl.bfloat16).to(tl.float32)
            y3 = (d * inv * w3 * g3).to(tl.bfloat16).to(tl.float32)
            word, scale, slot = _iq4_quantize_four(y0, y1, y2, y3, lane, EXACT_DIV)
            out_group = head * groups_per_head + group_local
            tl.store(packed_out + m * PACKED_ROW_STRIDE + out_group * 8 + slot, word, valid)
            tl.store(scales_out + m * SCALES_ROW_STRIDE + out_group + lane * 0, scale, valid & (lane == 0))
