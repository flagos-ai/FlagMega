# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernel for ragged GDN causal depthwise convolution."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _conv_accum(total, value, weight, ROUND_PRODUCTS: tl.constexpr, DTYPE: tl.constexpr):
    if ROUND_PRODUCTS:
        return total + (value * weight).to(DTYPE).to(tl.float32)
    return tl.fma(value, weight, total)


@triton.jit
def _ragged_gdn_conv_small(
    state_ptr,
    state_out_ptr,
    qkv_ptr,
    conv_weight_ptr,
    output_ptr,
    begin,
    end,
    channel,
    valid,
    base,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
    DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
):
    h0 = tl.load(state_ptr + base, valid, other=0).to(tl.float32)
    h1 = tl.load(state_ptr + base + LANES, valid, other=0).to(tl.float32) if HISTORY > 1 else h0
    h2 = tl.load(state_ptr + base + 2 * LANES, valid, other=0).to(tl.float32) if HISTORY > 2 else h0
    h3 = tl.load(state_ptr + base + 3 * LANES, valid, other=0).to(tl.float32) if HISTORY > 3 else h0
    w_base = conv_weight_ptr + channel * (HISTORY + 1)
    w0 = tl.load(w_base + 0, valid, other=0).to(tl.float32)
    w1 = tl.load(w_base + 1, valid, other=0).to(tl.float32)
    w2 = tl.load(w_base + 2, valid, other=0).to(tl.float32) if HISTORY >= 2 else w0
    w3 = tl.load(w_base + 3, valid, other=0).to(tl.float32) if HISTORY >= 3 else w0
    w4 = tl.load(w_base + 4, valid, other=0).to(tl.float32) if HISTORY >= 4 else w0
    w_cur = w4 if HISTORY == 4 else (w3 if HISTORY == 3 else (w2 if HISTORY == 2 else w1))
    for token in tl.range(begin, end):
        current = tl.load(qkv_ptr + token * CHANNELS + channel, valid, other=0).to(tl.float32)
        total = tl.full((TILE,), 0, tl.float32)
        if CURRENT_FIRST:
            total = _conv_accum(total, current, w_cur, ROUND_PRODUCTS, DTYPE)
        total = _conv_accum(total, h0, w0, ROUND_PRODUCTS, DTYPE)
        if HISTORY > 1:
            total = _conv_accum(total, h1, w1, ROUND_PRODUCTS, DTYPE)
        if HISTORY > 2:
            total = _conv_accum(total, h2, w2, ROUND_PRODUCTS, DTYPE)
        if HISTORY > 3:
            total = _conv_accum(total, h3, w3, ROUND_PRODUCTS, DTYPE)
        if not CURRENT_FIRST:
            total = _conv_accum(total, current, w_cur, ROUND_PRODUCTS, DTYPE)
        if ROUND_BEFORE_ACTIVATION:
            total = total.to(DTYPE).to(tl.float32)
        activated = total / (1.0 + tl.exp(-total))
        tl.store(output_ptr + token * CHANNELS + channel, activated, valid)
        if HISTORY == 1:
            h0 = current
        elif HISTORY == 2:
            h0, h1 = h1, current
        elif HISTORY == 3:
            h0, h1, h2 = h1, h2, current
        else:
            h0, h1, h2, h3 = h1, h2, h3, current
    tl.store(state_out_ptr + base, h0, valid)
    if HISTORY > 1:
        tl.store(state_out_ptr + base + LANES, h1, valid)
    if HISTORY > 2:
        tl.store(state_out_ptr + base + 2 * LANES, h2, valid)
    if HISTORY > 3:
        tl.store(state_out_ptr + base + 3 * LANES, h3, valid)


@triton.jit
def _ragged_gdn_conv_general(
    state_ptr,
    state_out_ptr,
    qkv_ptr,
    conv_weight_ptr,
    output_ptr,
    begin,
    end,
    channel,
    valid,
    base,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
    DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
):
    H_PAD: tl.constexpr = triton.next_power_of_2(HISTORY)
    taps = tl.arange(0, H_PAD)
    tap_valid = (taps[:, None] < HISTORY) & valid[None, :]
    history = tl.load(state_ptr + base[None, :] + taps[:, None] * LANES, tap_valid, other=0).to(tl.float32)
    weights = tl.load(
        conv_weight_ptr + channel[None, :] * (HISTORY + 1) + taps[:, None],
        tap_valid,
        other=0,
    ).to(tl.float32)
    w_cur = tl.load(conv_weight_ptr + channel * (HISTORY + 1) + HISTORY, valid, other=0).to(tl.float32)
    for token in tl.range(begin, end):
        current = tl.load(qkv_ptr + token * CHANNELS + channel, valid, other=0).to(tl.float32)
        total = tl.full((TILE,), 0, tl.float32)
        if CURRENT_FIRST:
            total = _conv_accum(total, current, w_cur, ROUND_PRODUCTS, DTYPE)
        for tap in tl.static_range(0, HISTORY):
            h_tap = tl.sum(tl.where(taps[:, None] == tap, history, 0.0), axis=0)
            w_tap = tl.sum(tl.where(taps[:, None] == tap, weights, 0.0), axis=0)
            total = _conv_accum(total, h_tap, w_tap, ROUND_PRODUCTS, DTYPE)
        if not CURRENT_FIRST:
            total = _conv_accum(total, current, w_cur, ROUND_PRODUCTS, DTYPE)
        if ROUND_BEFORE_ACTIVATION:
            total = total.to(DTYPE).to(tl.float32)
        activated = total / (1.0 + tl.exp(-total))
        tl.store(output_ptr + token * CHANNELS + channel, activated, valid)
        shifted = tl.zeros((H_PAD, TILE), tl.float32)
        for tap in tl.static_range(0, HISTORY - 1):
            next_val = tl.sum(tl.where(taps[:, None] == tap + 1, history, 0.0), axis=0)
            shifted = tl.where(taps[:, None] == tap, next_val[None, :], shifted)
        history = tl.where(taps[:, None] == HISTORY - 1, current[None, :], shifted)
    tl.store(state_out_ptr + base[None, :] + taps[:, None] * LANES, history, tap_valid)


@triton.jit
def ragged_gdn_convolution_kernel(
    state_ptr,
    state_out_ptr,
    slots_ptr,
    offsets_ptr,
    qkv_ptr,
    conv_weight_ptr,
    output_ptr,
    CHANNELS: tl.constexpr,
    HISTORY: tl.constexpr,
    LANES: tl.constexpr,
    TILE: tl.constexpr,
    TILES: tl.constexpr,
    DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
):
    tl.static_assert(HISTORY >= 1)
    task = tl.program_id(0)
    sequence = task // TILES
    channel = (task % TILES) * TILE + tl.arange(0, TILE)
    slot = tl.load(slots_ptr + sequence)
    begin = tl.load(offsets_ptr + sequence)
    end = tl.load(offsets_ptr + sequence + 1)
    valid = channel < CHANNELS
    base = slot * (CHANNELS * HISTORY) + ((channel // LANES) * (HISTORY * LANES) + channel % LANES)
    if HISTORY <= 4:
        _ragged_gdn_conv_small(
            state_ptr, state_out_ptr, qkv_ptr, conv_weight_ptr, output_ptr,
            begin, end, channel, valid, base,
            CHANNELS, HISTORY, LANES, TILE, DTYPE,
            ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
        )
    else:
        _ragged_gdn_conv_general(
            state_ptr, state_out_ptr, qkv_ptr, conv_weight_ptr, output_ptr,
            begin, end, channel, valid, base,
            CHANNELS, HISTORY, LANES, TILE, DTYPE,
            ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
        )


__all__ = ["ragged_gdn_convolution_kernel"]
