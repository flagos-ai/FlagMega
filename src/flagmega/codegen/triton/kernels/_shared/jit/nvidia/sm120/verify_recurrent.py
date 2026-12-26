# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Recurrent projections and scan operations for transactional verification."""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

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
def _load_state_quad(pointer):
    return tl.inline_asm_elementwise(
        "ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];",
        constraints="=f,=f,=f,=f,l", args=[pointer],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )


@triton.jit
def _replay_rank_one(s0, s1, s2, s3, trace_k, trace_delta, trace_decay, row, col, first, keep):
    for t in range(keep):
        record = first + t * 32
        decay = tl.load(trace_decay + record)
        delta = tl.load(trace_delta + record * 128 + row)[:, None]
        k0, k1, k2, k3 = _load_state_quad(trace_k + record * 128 + col)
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
