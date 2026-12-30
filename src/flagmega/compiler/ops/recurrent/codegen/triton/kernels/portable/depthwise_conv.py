# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernels for depthwise state convolution and dynamic conv."""

from __future__ import annotations

import triton
import triton.language as tl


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
