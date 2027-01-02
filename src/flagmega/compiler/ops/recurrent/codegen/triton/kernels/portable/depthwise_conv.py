# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernels for depthwise state convolution and dynamic conv."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _depthwise_state_conv_step1(
    source_ptr, weight_ptr, history_ptr, result_ptr, updated_ptr,
    channel, valid,
    HISTORY_SIZE: tl.constexpr, KERNEL: tl.constexpr, DILATION: tl.constexpr,
    HISTORY_STRIDE_0: tl.constexpr, UPDATED_STRIDE_0: tl.constexpr, WEIGHT_STRIDE_0: tl.constexpr,
    DTYPE: tl.constexpr, ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr, CURRENT_FIRST: tl.constexpr,
):
    w_pad: tl.constexpr = triton.next_power_of_2(KERNEL)
    h_pad: tl.constexpr = triton.next_power_of_2(HISTORY_SIZE)
    x_cur = tl.load(source_ptr + channel, valid, 0).to(tl.float32)
    w_idx = tl.arange(0, w_pad)
    w = tl.load(
        weight_ptr + channel[:, None] * WEIGHT_STRIDE_0 + w_idx[None, :],
        valid[:, None] & (w_idx[None, :] < KERNEL),
        0,
    ).to(tl.float32)
    h_idx = tl.arange(0, h_pad)
    h_mask = valid[:, None] & (h_idx[None, :] < HISTORY_SIZE)
    h = tl.load(history_ptr + channel[:, None] * HISTORY_STRIDE_0 + h_idx[None, :], h_mask, 0).to(tl.float32)
    result = tl.full((64,), 0.0, tl.float32)
    for tap in tl.static_range(0, KERNEL):
        index = (tap + KERNEL - 1) % KERNEL if CURRENT_FIRST else tap
        pos = index * DILATION - HISTORY_SIZE
        if pos < 0:
            value = tl.sum(tl.where(h_idx[None, :] == (pos + HISTORY_SIZE), h, 0.0), axis=1)
        else:
            value = x_cur
        weight = tl.sum(tl.where(w_idx[None, :] == index, w, 0.0), axis=1)
        if ROUND_PRODUCTS:
            result += (value * weight).to(DTYPE).to(tl.float32)
        else:
            result = tl.fma(value, weight, result)
    if ROUND_BEFORE_ACTIVATION:
        result = result.to(DTYPE).to(tl.float32)
    tl.store(result_ptr + channel, result * tl.sigmoid(result), valid)
    h_next = tl.load(
        history_ptr + channel[:, None] * HISTORY_STRIDE_0 + (h_idx[None, :] + 1),
        valid[:, None] & (h_idx[None, :] < HISTORY_SIZE - 1),
        0,
    ).to(tl.float32)
    upd = tl.where(h_idx[None, :] == HISTORY_SIZE - 1, x_cur[:, None], h_next)
    tl.store(updated_ptr + channel[:, None] * UPDATED_STRIDE_0 + h_idx[None, :], upd, h_mask)


@triton.jit
def depthwise_state_convolution_kernel(
    source_ptr,
    weight_ptr,
    history_ptr,
    result_ptr,
    updated_ptr,
    tokens,
    CHANNELS: tl.constexpr,
    HISTORY_SIZE: tl.constexpr,
    KERNEL: tl.constexpr,
    DILATION: tl.constexpr,
    HISTORY_STRIDE_0: tl.constexpr,
    HISTORY_STRIDE_1: tl.constexpr,
    UPDATED_STRIDE_0: tl.constexpr,
    UPDATED_STRIDE_1: tl.constexpr,
    SOURCE_STRIDE_0: tl.constexpr,
    SOURCE_STRIDE_1: tl.constexpr,
    WEIGHT_STRIDE_0: tl.constexpr,
    WEIGHT_STRIDE_LAST: tl.constexpr,
    RESULT_STRIDE_0: tl.constexpr,
    RESULT_STRIDE_1: tl.constexpr,
    DTYPE: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    ROUND_BEFORE_ACTIVATION: tl.constexpr,
    CURRENT_FIRST: tl.constexpr,
    TRANSACTIONAL_VERIFY: tl.constexpr = False,
):
    channel = tl.program_id(0) * 64 + tl.arange(0, 64)
    valid = channel < CHANNELS
    if (  # noqa: SIM102
        not TRANSACTIONAL_VERIFY
        and HISTORY_SIZE > 0 and HISTORY_SIZE <= 16 and KERNEL > 0 and KERNEL <= 8
        and HISTORY_SIZE == (KERNEL - 1) * DILATION
        and HISTORY_STRIDE_1 == 1 and UPDATED_STRIDE_1 == 1
        and SOURCE_STRIDE_1 == 1 and RESULT_STRIDE_1 == 1 and WEIGHT_STRIDE_LAST == 1
    ):
        if tokens == 1:
            _depthwise_state_conv_step1(
                source_ptr, weight_ptr, history_ptr, result_ptr, updated_ptr,
                channel, valid, HISTORY_SIZE, KERNEL, DILATION,
                HISTORY_STRIDE_0, UPDATED_STRIDE_0, WEIGHT_STRIDE_0,
                DTYPE, ROUND_PRODUCTS, ROUND_BEFORE_ACTIVATION, CURRENT_FIRST,
            )
            return
    for token in tl.range(0, tokens):
        result = tl.full((64,), 0.0, tl.float32)
        for tap in tl.static_range(0, KERNEL):
            index = (tap + KERNEL - 1) % KERNEL if CURRENT_FIRST else tap
            position = token + index * DILATION - HISTORY_SIZE
            history_index = channel * HISTORY_STRIDE_0 + (position + HISTORY_SIZE) * HISTORY_STRIDE_1
            source_index = channel * SOURCE_STRIDE_1 + position * SOURCE_STRIDE_0
            past = tl.load(history_ptr + history_index, valid & (position < 0), 0).to(tl.float32)
            current = tl.load(source_ptr + source_index, valid & (position >= 0), 0).to(tl.float32)
            value = tl.where(position < 0, past, current)
            weight_index = channel * WEIGHT_STRIDE_0 + index * WEIGHT_STRIDE_LAST
            weight = tl.load(weight_ptr + weight_index, valid, 0).to(tl.float32)
            if ROUND_PRODUCTS:
                result += (value * weight).to(DTYPE).to(tl.float32)
            else:
                result = tl.fma(value, weight, result)
        if ROUND_BEFORE_ACTIVATION:
            result = result.to(DTYPE).to(tl.float32)
        out_index = token * RESULT_STRIDE_0 + channel * RESULT_STRIDE_1
        tl.store(result_ptr + out_index, result * tl.sigmoid(result), valid)
        if TRANSACTIONAL_VERIFY:
            raw_val = tl.load(
                source_ptr + token * SOURCE_STRIDE_0 + channel * SOURCE_STRIDE_1,
                valid,
                0,
            ).to(tl.float32)
            ring_slot = token % HISTORY_SIZE
            tl.store(
                updated_ptr + channel * UPDATED_STRIDE_0 + ring_slot * UPDATED_STRIDE_1,
                raw_val,
                valid,
            )
    if not TRANSACTIONAL_VERIFY:
        for index in tl.static_range(0, HISTORY_SIZE):
            position = tokens + index - HISTORY_SIZE
            history_index = channel * HISTORY_STRIDE_0 + (position + HISTORY_SIZE) * HISTORY_STRIDE_1
            source_index = channel * SOURCE_STRIDE_1 + position * SOURCE_STRIDE_0
            old = tl.load(history_ptr + history_index, valid & (position < 0), 0).to(tl.float32)
            new = tl.load(source_ptr + source_index, valid & (position >= 0), 0).to(tl.float32)
            target = channel * UPDATED_STRIDE_0 + index * UPDATED_STRIDE_1
            tl.store(updated_ptr + target, tl.where(position < 0, old, new), valid)


@triton.jit
def dynamic_conv_portable_kernel(
    value_ptr,
    dynamic_weights_ptr,
    base_kernel_ptr,
    result_ptr,
    tokens,
    HIDDEN: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    GROUPS: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    SIDE: tl.constexpr,
    BLOCK: tl.constexpr,
    TILES_C: tl.constexpr,
    DTYPE: tl.constexpr,
):
    task = tl.program_id(0)
    token = task // TILES_C
    tile = task % TILES_C
    if token >= tokens:
        return
    c = tile * BLOCK + tl.arange(0, BLOCK)
    valid = c < HIDDEN
    group = c // GROUP_SIZE
    dyn_row = token * (2 * KERNEL_SIZE * GROUPS) + SIDE * KERNEL_SIZE * GROUPS
    base_side = SIDE * KERNEL_SIZE * HIDDEN
    acc = tl.zeros((BLOCK,), tl.float32)
    for tap in tl.static_range(0, KERNEL_SIZE):
        base_w = tl.load(base_kernel_ptr + base_side + tap * HIDDEN + c, valid, 0.0).to(tl.float32)
        dyn_w = tl.load(dynamic_weights_ptr + dyn_row + tap * GROUPS + group, valid, 0.0).to(tl.float32)
        src_t = token - tap
        x_val = tl.load(value_ptr + src_t * HIDDEN + c, valid & (src_t >= 0), 0.0).to(tl.float32)
        acc += (base_w + dyn_w) * x_val
    tl.store(result_ptr + token * HIDDEN + c, acc.to(DTYPE), valid)


__all__ = ["depthwise_state_convolution_kernel", "dynamic_conv_portable_kernel"]
