# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 high-throughput chunked-WY prefill and register-resident verify scan for GDN."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.compiler.ops.recurrent.codegen.triton.kernels.platforms.nvidia.sm120.verify_recurrent import (
    _load_state_quad,
)


@triton.jit
def _sm120_wy_prepare(
    qkv_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, wy_ptr, wy_qk_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, TILED: tl.constexpr,
    ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr, ROUND_BETA: tl.constexpr,
    QK_EPSILON: tl.constexpr,
):
    chunk: tl.constexpr = 32
    pairs: tl.constexpr = HEADS // KEY_HEADS
    num_chunks = tl.cdiv(tokens, chunk)
    total_tasks = num_chunks * KEY_HEADS
    row = tl.arange(0, chunk)
    col = tl.arange(0, chunk)
    feature = tl.arange(0, 128)
    lower = row[:, None] > col[None, :]
    causal = row[:, None] >= col[None, :]
    identity = (row[:, None] == col[None, :]).to(tl.float32)
    scale: tl.constexpr = 128 ** -0.5

    for task in tl.range(tl.program_id(0), total_tasks, tl.num_programs(0)):
        key_head = task % KEY_HEADS
        chunk_id = task // KEY_HEADS
        token = chunk_id * chunk + row
        live = token < tokens
        qkv_row = qkv_ptr + token[:, None].to(tl.int64) * QKV_STRIDE
        qk_off = key_head * 128 + feature[None, :]
        q = tl.load(qkv_row + qk_off, live[:, None], 0.0).to(tl.float32)
        k = tl.load(qkv_row + KEY_HEADS * 128 + qk_off, live[:, None], 0.0).to(tl.float32)
        q_sq = tl.sum(q * q, 1)
        k_sq = tl.sum(k * k, 1)
        if ADD_EPSILON:
            q = q * tl.rsqrt(q_sq + QK_EPSILON)[:, None]
            k = k * tl.rsqrt(k_sq + QK_EPSILON)[:, None]
        else:
            q = q / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)[:, None]
            k = k / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)[:, None]
        if ROUND_QK:
            q = q.to(QKV_DTYPE).to(tl.float32)
            k = k.to(QKV_DTYPE).to(tl.float32)
        q = tl.where(live[:, None], q * scale, 0.0)
        k = tl.where(live[:, None], k, 0.0)

        key_norm = tl.sum(k * k, 1)
        q16 = q.to(tl.float16)
        k16 = k.to(tl.float16)
        rk = k16.to(tl.float32)
        rnorm = tl.sum(rk * rk, 1)
        kscale = tl.sqrt(key_norm / tl.where(rnorm > 0.0, rnorm, 1.0))
        gram = tl.dot(k16, tl.trans(k16)) * kscale[:, None] * kscale[None, :]
        qk_score = tl.dot(q16, tl.trans(k16)) * kscale[None, :]

        qk_base = (chunk_id.to(tl.int64) * KEY_HEADS + key_head) * (chunk * 256) + row * 256
        tl.store(wy_qk_ptr + qk_base[:, None] + feature[None, :], q16)
        tl.store(wy_qk_ptr + qk_base[:, None] + 128 + feature[None, :], k16)

        for pair in tl.static_range(pairs):
            head = key_head + pair * KEY_HEADS if TILED else key_head * pairs + pair
            a_log_val = tl.load(a_log_ptr + head).to(tl.float32)
            bias = tl.load(dt_bias_ptr + head).to(tl.float32)
            gidx = token.to(tl.int64) * HEADS + head
            beta = tl.sigmoid(tl.load(b_ptr + gidx, live, 0.0).to(tl.float32))
            if ROUND_BETA:
                beta = beta.to(GATE_DTYPE).to(tl.float32)
            beta = tl.where(live, beta, 0.0)
            din = tl.load(a_ptr + gidx, live, 0.0).to(tl.float32) + bias
            softplus = tl.where(din > 20.0, din, libdevice.log1p(libdevice.exp(din)))
            log_decay = tl.where(live, -libdevice.exp(a_log_val) * softplus, 0.0)
            g = tl.cumsum(log_decay, 0)
            end = tl.sum(log_decay, 0)
            atten = tl.exp(tl.where(causal, g[:, None] - g[None, :], 0.0))
            coeff = tl.where(lower, -beta[:, None] * atten * gram, 0.0)
            inv = identity + tl.where(
                ((row[:, None] // 2) == (col[None, :] // 2)) & lower, coeff, 0.0,
            )
            for shift in tl.static_range(2, 6):
                blk = 1 << shift
                half = blk >> 1
                cross = (
                    ((row[:, None] // blk) == (col[None, :] // blk))
                    & (((row[:, None] // half) & 1) == 1)
                    & (((col[None, :] // half) & 1) == 0)
                )
                sub_a = tl.where(cross, coeff, 0.0)
                inv = inv + tl.dot(inv, tl.dot(sub_a, inv, input_precision="tf32"), input_precision="tf32")
            score = tl.where(causal, qk_score * atten, 0.0)
            wy_base = (chunk_id.to(tl.int64) * HEADS + head) * (chunk * 68) + row * 68
            tl.store(wy_ptr + wy_base[:, None] + col[None, :], inv.to(tl.float16))
            tl.store(wy_ptr + wy_base[:, None] + 32 + col[None, :], score.to(tl.float16))
            tl.store(wy_ptr + wy_base + 64, beta.to(tl.float16))
            tl.store(wy_ptr + wy_base + 65, tl.exp(g).to(tl.float16))
            tl.store(wy_ptr + wy_base + 66, tl.exp(tl.minimum(end - g, 0.0)).to(tl.float16))
            tl.store(wy_ptr + wy_base + 67, tl.exp(end).to(tl.float16))


@triton.jit
def _sm120_wy_update(
    qkv_ptr, state_in_ptr, state_out_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    OUT_DTYPE: tl.constexpr, TILED: tl.constexpr, ROUND_CORE: tl.constexpr,
):
    chunk: tl.constexpr = 32
    v_tile: tl.constexpr = 32
    stripes: tl.constexpr = 128 // v_tile
    pairs: tl.constexpr = HEADS // KEY_HEADS
    task = tl.program_id(0)
    head = task // stripes
    v_off = (task % stripes) * v_tile + tl.arange(0, v_tile)
    k_off = tl.arange(0, 128)
    row = tl.arange(0, chunk)
    col = tl.arange(0, chunk)
    key_head = head % KEY_HEADS if TILED else head // pairs

    s_idx = head.to(tl.int64) * 16384 + v_off[None, :].to(tl.int64) * 128 + k_off[:, None]
    state = tl.load(state_in_ptr + s_idx).to(tl.float32)
    num_chunks = tl.cdiv(tokens, chunk)
    for chunk_id in tl.range(0, num_chunks, num_stages=2):
        token = chunk_id * chunk + row
        live = token < tokens
        qk_base = (chunk_id.to(tl.int64) * KEY_HEADS + key_head) * (chunk * 256) + row * 256
        q = tl.load(wy_qk_ptr + qk_base[:, None] + k_off[None, :])
        k = tl.load(wy_qk_ptr + qk_base[:, None] + 128 + k_off[None, :])
        wy_chunk = wy_ptr + (chunk_id.to(tl.int64) * HEADS + head) * (chunk * 68)
        wy_row = wy_chunk + row * 68
        inv = tl.load(wy_row[:, None] + col[None, :])
        score = tl.load(wy_row[:, None] + 32 + col[None, :])
        beta = tl.load(wy_row + 64).to(tl.float32)
        pref = tl.load(wy_row + 65).to(tl.float32)
        suff = tl.load(wy_row + 66).to(tl.float32)
        cdec = tl.load(wy_chunk + 67).to(tl.float32)
        v_base = qkv_ptr + token[:, None].to(tl.int64) * QKV_STRIDE + (2 * KEY_HEADS + head) * 128
        v = tl.load(v_base + v_off[None, :], live[:, None], 0.0).to(tl.float32)
        s16 = state.to(tl.float16)
        recalled = tl.dot(k, s16)
        rhs = beta[:, None] * (v - pref[:, None] * recalled)
        upd = tl.dot(inv, rhs.to(tl.float16))
        core = tl.dot(score, upd.to(tl.float16)) + pref[:, None] * tl.dot(q, s16)
        state = tl.dot(tl.trans(k), (suff[:, None] * upd).to(tl.float16), state * cdec)
        if ROUND_CORE:
            core = core.to(OUT_DTYPE).to(tl.float32)
        c_idx = (token[:, None].to(tl.int64) * HEADS + head) * 128 + v_off[None, :]
        tl.store(wy_core_ptr + c_idx, core, live[:, None])
    tl.store(state_out_ptr + s_idx, state)


@triton.jit
def _sm120_wy_norm(
    z_ptr, norm_w_ptr, wy_core_ptr, output_ptr, tokens,
    HEADS: tl.constexpr, OUT_DTYPE: tl.constexpr, SIGMOID_GATE: tl.constexpr, EPSILON: tl.constexpr,
):
    chunk: tl.constexpr = 32
    num_chunks = tl.cdiv(tokens, chunk)
    total_tasks = num_chunks * HEADS
    row = tl.arange(0, chunk)
    feature = tl.arange(0, 128)
    gamma = tl.load(norm_w_ptr + feature).to(tl.float32)
    for task in tl.range(tl.program_id(0), total_tasks, tl.num_programs(0)):
        head = task % HEADS
        token = (task // HEADS) * chunk + row
        live = token < tokens
        idx = (token[:, None].to(tl.int64) * HEADS + head) * 128 + feature[None, :]
        core = tl.load(wy_core_ptr + idx, live[:, None], 0.0).to(tl.float32)
        rms = tl.rsqrt(tl.sum(core * core, 1) / 128.0 + EPSILON)
        z = tl.load(z_ptr + idx, live[:, None], 0.0).to(tl.float32)
        gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
        tl.store(output_ptr + idx, (core * rms[:, None] * gamma[None, :] * gated).to(OUT_DTYPE), live[:, None])


@triton.jit
def dispatch_sm120_chunked_wy_phase(
    qkv_ptr, z_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
    state_in_ptr, state_out_ptr, output_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
    HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr,
    TILED: tl.constexpr, ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROUND_CORE: tl.constexpr, SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr, QK_EPSILON: tl.constexpr, PHASE: tl.constexpr,
):
    """Unified multi-phase dispatcher for SM120 FP16-TC chunked-WY prefill."""
    if PHASE == 0:
        _sm120_wy_prepare(
            qkv_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, wy_ptr, wy_qk_ptr, tokens,
            HEADS, KEY_HEADS, QKV_STRIDE, QKV_DTYPE, GATE_DTYPE, TILED,
            ADD_EPSILON, ROUND_QK, ROUND_BETA, QK_EPSILON,
        )
    elif PHASE == 1:
        _sm120_wy_update(
            qkv_ptr, state_in_ptr, state_out_ptr, wy_ptr, wy_qk_ptr, wy_core_ptr, tokens,
            HEADS, KEY_HEADS, QKV_STRIDE, OUT_DTYPE, TILED, ROUND_CORE,
        )
    else:
        _sm120_wy_norm(z_ptr, norm_w_ptr, wy_core_ptr, output_ptr, tokens, HEADS, OUT_DTYPE, SIGMOID_GATE, EPSILON)


@triton.jit(do_not_specialize=["tokens"])
def sm120_verify_scan_head(
    qkv_ptr, z_ptr, b_ptr, a_ptr, a_log_ptr, dt_bias_ptr, norm_w_ptr,
    state_in_ptr, trace_k_ptr, trace_delta_ptr, trace_decay_ptr, output_ptr,
    tokens, HEADS: tl.constexpr, KEY_HEADS: tl.constexpr, QKV_STRIDE: tl.constexpr,
    QKV_DTYPE: tl.constexpr, GATE_DTYPE: tl.constexpr, OUT_DTYPE: tl.constexpr,
    TILED: tl.constexpr, ADD_EPSILON: tl.constexpr, ROUND_QK: tl.constexpr,
    ROUND_BETA: tl.constexpr, ROUND_CORE: tl.constexpr, SIGMOID_GATE: tl.constexpr,
    EPSILON: tl.constexpr, QK_EPSILON: tl.constexpr,
):
    """Single-pass 8-warp register-resident transactional verify scan (zero state spills)."""
    head = tl.program_id(0)
    key_head = head % KEY_HEADS if TILED else head // (HEADS // KEY_HEADS)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(1, layout))
    col = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout)) * 4
    s_ptr = state_in_ptr + head.to(tl.int64) * 16384 + row[:, None] * 128 + col[None, :]
    s0, s1, s2, s3 = _load_state_quad(s_ptr)

    rate = -libdevice.exp(tl.load(a_log_ptr + head).to(tl.float32))
    bias = tl.load(dt_bias_ptr + head).to(tl.float32)
    gamma = tl.load(norm_w_ptr + row).to(tl.float32)
    scale: tl.constexpr = 128 ** -0.5

    for token in tl.range(0, tokens):
        qkv_row = qkv_ptr + token.to(tl.int64) * QKV_STRIDE
        q_ptr = qkv_row + key_head * 128 + col
        k_ptr = qkv_row + (KEY_HEADS + key_head) * 128 + col
        q0 = tl.load(q_ptr).to(tl.float32)
        q1 = tl.load(q_ptr + 1).to(tl.float32)
        q2 = tl.load(q_ptr + 2).to(tl.float32)
        q3 = tl.load(q_ptr + 3).to(tl.float32)
        k0 = tl.load(k_ptr).to(tl.float32)
        k1 = tl.load(k_ptr + 1).to(tl.float32)
        k2 = tl.load(k_ptr + 2).to(tl.float32)
        k3 = tl.load(k_ptr + 3).to(tl.float32)

        q_sq = tl.sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 0)
        k_sq = tl.sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3, 0)
        if ADD_EPSILON:
            q_inv = tl.rsqrt(q_sq + QK_EPSILON)
            k_inv = tl.rsqrt(k_sq + QK_EPSILON)
        else:
            q_inv = 1.0 / tl.maximum(tl.sqrt(q_sq), QK_EPSILON)
            k_inv = 1.0 / tl.maximum(tl.sqrt(k_sq), QK_EPSILON)
        q0, q1, q2, q3 = q0 * q_inv, q1 * q_inv, q2 * q_inv, q3 * q_inv
        k0, k1, k2, k3 = k0 * k_inv, k1 * k_inv, k2 * k_inv, k3 * k_inv
        if ROUND_QK:
            q0 = q0.to(QKV_DTYPE).to(tl.float32)
            q1 = q1.to(QKV_DTYPE).to(tl.float32)
            q2 = q2.to(QKV_DTYPE).to(tl.float32)
            q3 = q3.to(QKV_DTYPE).to(tl.float32)
            k0 = k0.to(QKV_DTYPE).to(tl.float32)
            k1 = k1.to(QKV_DTYPE).to(tl.float32)
            k2 = k2.to(QKV_DTYPE).to(tl.float32)
            k3 = k3.to(QKV_DTYPE).to(tl.float32)

        gidx = token.to(tl.int64) * HEADS + head
        beta = tl.sigmoid(tl.load(b_ptr + gidx).to(tl.float32))
        if ROUND_BETA:
            beta = beta.to(GATE_DTYPE).to(tl.float32)
        din = tl.load(a_ptr + gidx).to(tl.float32) + bias
        softplus = tl.where(din > 20.0, din, libdevice.log1p(libdevice.exp(din)))
        decay = libdevice.exp(rate * softplus)

        s0 = libdevice.mul_rn(s0, decay)
        s1 = libdevice.mul_rn(s1, decay)
        s2 = libdevice.mul_rn(s2, decay)
        s3 = libdevice.mul_rn(s3, decay)
        recalled = tl.sum(s0 * k0[None, :] + s1 * k1[None, :] + s2 * k2[None, :] + s3 * k3[None, :], 1)
        val = tl.load(qkv_row + (2 * KEY_HEADS + head) * 128 + row).to(tl.float32)
        delta = (val - recalled) * beta
        s0 = tl.fma(delta[:, None], k0[None, :], s0)
        s1 = tl.fma(delta[:, None], k1[None, :], s1)
        s2 = tl.fma(delta[:, None], k2[None, :], s2)
        s3 = tl.fma(delta[:, None], k3[None, :], s3)

        tk = trace_k_ptr + gidx * 128 + col
        tl.store(tk, k0)
        tl.store(tk + 1, k1)
        tl.store(tk + 2, k2)
        tl.store(tk + 3, k3)
        tl.store(trace_delta_ptr + gidx * 128 + row, delta)
        tl.store(trace_decay_ptr + gidx, decay)

        ro = tl.sum(s0 * q0[None, :] + s1 * q1[None, :] + s2 * q2[None, :] + s3 * q3[None, :], 1) * scale
        if ROUND_CORE:
            ro = ro.to(OUT_DTYPE).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(ro * ro, 0) / 128.0 + EPSILON)
        out_idx = gidx * 128 + row
        z = tl.load(z_ptr + out_idx).to(tl.float32)
        gated = tl.sigmoid(z) if SIGMOID_GATE else (tl.sigmoid(z) * z)
        tl.store(output_ptr + out_idx, (ro * inv_rms * gamma * gated).to(OUT_DTYPE))
