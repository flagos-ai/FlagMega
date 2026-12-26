# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent projections and scan operations for transactional verification."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm90.gdn_whole_head_phased import (
    _sm90_load4,
    _sm90_sigmoid_v5,
    normalized_qk_v5,
)
from flagmega.ir.schemas.states.speculative_verify import VERIFY_TRACE_LAYOUT

decay_layout, _ = VERIFY_TRACE_LAYOUT["gdn_trace_decay"]
layer_count, *_ = decay_layout
_TRACE_LAYER_COUNT = tl.constexpr(layer_count)


@triton.jit
def _conv_history(channel, PACK: tl.constexpr, ROW_STRIDE: tl.constexpr):
    return channel if ROW_STRIDE == 8192 else channel // PACK * 3 * PACK + channel % PACK

@triton.jit
def _verify_conv(
    history, raw, weight, out, trace, FIRST_LAYER: tl.constexpr, SRC: tl.constexpr, DST: tl.constexpr,
    PACK: tl.constexpr, ROW_STRIDE: tl.constexpr, CURRENT_FIRST: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr, ROUND_ACTIVATION: tl.constexpr,
    tokens=8, TRACE_TOKENS: tl.constexpr = 8,
):
    local = tl.program_id(1)
    layer = local + FIRST_LAYER
    channel = tl.program_id(0) * 64 + tl.arange(0, 64)
    token = tl.arange(0, TRACE_TOKENS)
    live = token[:, None] < tokens
    src = raw + local * SRC[0] + channel[None, :]
    current = tl.load(src + token[:, None] * SRC[1], live, 0).to(tl.float32)
    tl.store(trace + (layer * TRACE_TOKENS + token[:, None]) * 8192 + channel[None, :], current, live)
    hist = history + layer * 24576 + _conv_history(channel, PACK, ROW_STRIDE)
    weight = weight + local * 32768 + channel * 4
    w_current = tl.load(weight + 3).to(tl.float32)
    accumulator = tl.full((TRACE_TOKENS, 64), 0.0, tl.float32)
    if CURRENT_FIRST:
        accumulator = current * w_current[None, :]
        if ROUND_PRODUCTS:
            accumulator = accumulator.to(tl.bfloat16).to(tl.float32)
    for tap in tl.static_range(3):
        previous = token + tap - 3
        sample = tl.load(src + previous[:, None] * SRC[1], (previous[:, None] >= 0) & live, 0).to(tl.float32)
        initial = tl.load(hist[None, :] + (previous[:, None] + 3) * ROW_STRIDE,
                          previous[:, None] < 0, 0).to(tl.float32)
        sample = tl.where(previous[:, None] < 0, initial, sample)
        w = tl.load(weight + tap).to(tl.float32)
        if ROUND_PRODUCTS:
            accumulator += (sample * w[None, :]).to(tl.bfloat16).to(tl.float32)
        else:
            accumulator = tl.fma(sample, w[None, :], accumulator)
    if not CURRENT_FIRST:
        if ROUND_PRODUCTS:
            accumulator += (current * w_current[None, :]).to(tl.bfloat16).to(tl.float32)
        else:
            accumulator = tl.fma(current, w_current[None, :], accumulator)
    if ROUND_ACTIVATION:
        accumulator = accumulator.to(tl.bfloat16).to(tl.float32)
    offset = local * DST[0] + token[:, None] * DST[1] + channel[None, :]
    tl.store(out + offset, accumulator * tl.sigmoid(accumulator), live)

@triton.jit
def _load_scan4(ptr):
    if ptr.dtype.element_ty == tl.float32:
        return _sm90_load4(ptr, ".cg")
    return (tl.load(ptr).to(tl.float32), tl.load(ptr + 1).to(tl.float32),
            tl.load(ptr + 2).to(tl.float32), tl.load(ptr + 3).to(tl.float32))

@triton.jit
def _replay_rank_one(s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, col, first, keep):
    for t in range(keep):
        record = first + t * 32
        decay = tl.load(trace_decay + record)
        delta = tl.load(trace_delta + record * 128 + row)[:, None]
        k0, k1, k2, k3 = _sm90_load4(trace_k + record * 128 + col, ".cg")
        s0 = libdevice.mul_rn(s0, decay) + libdevice.mul_rn(delta, k0[None, :])
        s1 = libdevice.mul_rn(s1, decay) + libdevice.mul_rn(delta, k1[None, :])
        s2 = libdevice.mul_rn(s2, decay) + libdevice.mul_rn(delta, k2[None, :])
        s3 = libdevice.mul_rn(s3, decay) + libdevice.mul_rn(delta, k3[None, :])
    return s0, s1, s2, s3

@triton.jit
def _store_committed_state(ptr, s0, s1, s2, s3):
    tl.inline_asm_elementwise(
        "st.global.cs.v4.f32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0;",
        "=r,l,f,f,f,f", [ptr.to(tl.uint64), s0, s1, s2, s3], dtype=tl.uint32, is_pure=False, pack=1,
    )

@triton.jit
def _pending_gdn_marker(trace_decay, layer, head, TRACE_TOKENS: tl.constexpr):
    return trace_decay + (_TRACE_LAYER_COUNT + layer) * TRACE_TOKENS * 32 + head

@triton.jit
def _verify_scan(
    state, qkv, z, beta, decay_gate, a_log, dt_bias, norm, out, trace_k, trace_delta, trace_decay,
    FIRST_LAYER: tl.constexpr, STRIDES: tl.constexpr, WARPS: tl.constexpr,
    TILED_HEADS: tl.constexpr, QK_EPS: tl.constexpr, EPS: tl.constexpr,
    q8_codes=None, q8_scales=None, STORE_Q8: tl.constexpr = None, tokens=8, TRACE_TOKENS: tl.constexpr = 8,
    LAZY_GDN: tl.constexpr = False,
):
    head = tl.program_id(0)
    local = tl.program_id(1)
    layer = local + FIRST_LAYER
    key_head = head % 16 if TILED_HEADS else head // 2
    rows_per_thread: tl.constexpr = 4 if q8_codes is not None else 2
    layout: tl.constexpr = gpu.BlockEncoding([rows_per_thread, 1], [1, 32], [WARPS, 1], [1, 0])
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(tl.arange(0, 128), gpu.SlicedEncoding(1, layout))
    state_ptr = state + ((layer * 32 + head) * 128 + row[:, None]) * 128 + lane[None, :] * 4
    s0, s1, s2, s3 = _sm90_load4(state_ptr, ".cg")
    if LAZY_GDN:
        first = layer * TRACE_TOKENS * 32 + head
        marker = _pending_gdn_marker(trace_decay, layer, head, TRACE_TOKENS)
        keep = -tl.load(marker).to(tl.int32)
        if keep > 0:
            s0, s1, s2, s3 = _replay_rank_one(
                s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, lane * 4, first, keep,
            )
            _store_committed_state(state_ptr, s0, s1, s2, s3)
            tl.debug_barrier()
            tl.store(marker, 0.0)
    decay_factor = -libdevice.exp(tl.load(a_log + local * 32 + head).to(tl.float32))
    time_bias = tl.load(dt_bias + local * 32 + head).to(tl.float32)
    if q8_codes is None:
        scratch = gpu.alloc((128,), tl.float32, nv_mma_shared_layout=False)
        scratch_ptr = gpu.local_ptr(scratch, (0,))
    norm_layout: tl.constexpr = gpu.BlockEncoding([1], [32], [WARPS], [0])
    base = gpu.set_layout(tl.arange(0, 32), norm_layout) * 4
    w0, w1, w2, w3 = _load_scan4(norm + local * 128 + base)
    for t in range(tokens):
        source = qkv + local * STRIDES[0][0] + t * STRIDES[0][1]
        q_ptr = source + key_head * 128 + lane * 4
        q0, q1, q2, q3 = _load_scan4(q_ptr)
        k0, k1, k2, k3 = _load_scan4(q_ptr + 2048)
        q0, q1, q2, q3 = normalized_qk_v5(q0, q1, q2, q3, lane, QK_EPS)
        k0, k1, k2, k3 = normalized_qk_v5(k0, k1, k2, k3, lane, QK_EPS)
        b = tl.sigmoid(tl.load(beta + local * STRIDES[2][0] + t * STRIDES[2][1] + head).to(tl.float32))
        exponent = tl.load(decay_gate + local * STRIDES[3][0] + t * STRIDES[3][1] + head) + time_bias
        softplus = tl.where(exponent > 20.0, exponent, libdevice.log1p(libdevice.exp(exponent)))
        decay = libdevice.exp(decay_factor * softplus)
        value = tl.load(source + 4096 + head * 128 + row)
        d0 = libdevice.mul_rn(s0, decay)
        d1 = libdevice.mul_rn(s1, decay)
        d2 = libdevice.mul_rn(s2, decay)
        d3 = libdevice.mul_rn(s3, decay)
        p0 = libdevice.mul_rn(d0, k0[None, :])
        p1 = libdevice.mul_rn(d1, k1[None, :])
        p2 = libdevice.mul_rn(d2, k2[None, :])
        p3 = libdevice.mul_rn(d3, k3[None, :])
        pred = tl.sum(((p0 + p1) + p2) + p3, 1)
        delta = ((value - pred) * b)[:, None]
        s0 = d0 + libdevice.mul_rn(delta, k0[None, :])
        s1 = d1 + libdevice.mul_rn(delta, k1[None, :])
        s2 = d2 + libdevice.mul_rn(delta, k2[None, :])
        s3 = d3 + libdevice.mul_rn(delta, k3[None, :])
        record = (layer * TRACE_TOKENS + t) * 32 + head
        k_ptr = trace_k + record * 128 + lane * 4
        tl.store(k_ptr, k0)
        tl.store(k_ptr + 1, k1)
        tl.store(k_ptr + 2, k2)
        tl.store(k_ptr + 3, k3)
        tl.store(trace_delta + record * 128 + row, tl.reshape(delta, (128,)))
        tl.store(trace_decay + record, decay)
        scale: tl.constexpr = 128 ** -0.5
        c0 = libdevice.mul_rn(s0, q0[None, :] * scale)
        c1 = libdevice.mul_rn(s1, q1[None, :] * scale)
        c2 = libdevice.mul_rn(s2, q2[None, :] * scale)
        c3 = libdevice.mul_rn(s3, q3[None, :] * scale)
        core = tl.sum(((c0 + c1) + c2) + c3, 1)
        if q8_codes is None:
            tl.store(scratch_ptr + row, core)
            tl.debug_barrier()
            c0 = tl.load(scratch_ptr + base)
            c1 = tl.load(scratch_ptr + base + 1)
            c2 = tl.load(scratch_ptr + base + 2)
            c3 = tl.load(scratch_ptr + base + 3)
        else:
            # Give each lane its four adjacent output channels for the Q8 store.
            core_layout: tl.constexpr = gpu.BlockEncoding([1, 4], [32, 1], [WARPS, 1], [1, 0])
            pair = gpu.set_layout(core.reshape((32, 4)), core_layout).reshape((32, 2, 2))
            even, odd = tl.split(pair)
            c0, c2 = tl.split(even)
            c1, c3 = tl.split(odd)
        rms = tl.rsqrt(tl.sum(((c0 * c0 + c1 * c1) + c2 * c2) + c3 * c3, 0) * (1.0 / 128.0) + EPS)
        z_ptr = z + local * STRIDES[1][0] + t * STRIDES[1][1] + head * 128 + base
        z0, z1, z2, z3 = _load_scan4(z_ptr)
        v0 = c0 * rms * w0 * _sm90_sigmoid_v5(z0)
        v1 = c1 * rms * w1 * _sm90_sigmoid_v5(z1)
        v2 = c2 * rms * w2 * _sm90_sigmoid_v5(z2)
        v3 = c3 * rms * w3 * _sm90_sigmoid_v5(z3)
        if out is not None:
            dst = out + local * STRIDES[4][0] + t * STRIDES[4][1] + head * 128 + base
            tl.store(dst, v0)
            tl.store(dst + 1, v1)
            tl.store(dst + 2, v2)
            tl.store(dst + 3, v3)
        if q8_codes is not None:
            group = t // 8 if TRACE_TOKENS > 8 else 0
            offset = local * (TRACE_TOKENS // 8) + group
            STORE_Q8(v0, v1, v2, v3, q8_codes + offset * 8192, q8_scales + offset * 1024, t % 8, head, 32)
        if q8_codes is None:
            tl.debug_barrier()
