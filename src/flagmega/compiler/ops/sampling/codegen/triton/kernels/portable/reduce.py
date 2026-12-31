# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton argmax combine and two-pass greedy sampling kernels."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def argmax_combine(left_value, left_index, right_value, right_index):
    # Match torch.argmax: NaN precedes every numeric value; ties (including
    # two NaNs and infinities) select the lowest logical index, not owner ID.
    left_nan = left_value != left_value  # noqa: PLR0124
    right_nan = right_value != right_value  # noqa: PLR0124
    tied = (left_value == right_value) | (left_nan & right_nan)
    take_left = (
        (left_nan & ~right_nan)
        | (~right_nan & (left_value > right_value))
        | (tied & (left_index < right_index))
    )
    return (
        tl.where(take_left, left_value, right_value),
        tl.where(take_left, left_index, right_index),
    )


@triton.jit
def two_pass_argmax_partials_kernel(
    logits_ptr,
    partial_max_ptr,
    partial_index_ptr,
    BATCH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    TILE: tl.constexpr,
    PARTIALS: tl.constexpr,
):
    for block in tl.range(tl.program_id(0), PARTIALS, tl.num_programs(0)):
        index = block * TILE + tl.arange(0, TILE)
        valid = index < VOCAB_SIZE
        if BATCH > 1:
            for row in tl.range(tl.program_id(1), BATCH, tl.num_programs(1)):
                logits = tl.load(logits_ptr + row * VOCAB_SIZE + index, mask=valid, other=-float("inf"))
                best, token = tl.reduce((logits, tl.where(valid, index, VOCAB_SIZE)), 0, argmax_combine)
                tl.store(partial_max_ptr + row * PARTIALS + block, best)
                tl.store(partial_index_ptr + row * PARTIALS + block, token)
        else:
            logits = tl.load(logits_ptr + index, mask=valid, other=-float("inf"))
            best, token = tl.reduce((logits, tl.where(valid, index, VOCAB_SIZE)), 0, argmax_combine)
            tl.store(partial_max_ptr + block, best)
            tl.store(partial_index_ptr + block, token)


@triton.jit
def two_pass_argmax_finalize_kernel(
    partial_max_ptr,
    partial_index_ptr,
    result_ptr,
    BATCH: tl.constexpr,
    VOCAB_SIZE: tl.constexpr,
    PARTIALS: tl.constexpr,
    FINALIZE_TILE: tl.constexpr,
):
    block = tl.arange(0, FINALIZE_TILE)
    valid = block < PARTIALS
    if BATCH > 1:
        for row in tl.range(tl.program_id(0), BATCH, tl.num_programs(0)):
            values = tl.load(partial_max_ptr + row * PARTIALS + block, mask=valid, other=-float("inf"))
            tokens = tl.load(partial_index_ptr + row * PARTIALS + block, mask=valid, other=VOCAB_SIZE)
            _, token = tl.reduce((values, tokens), 0, argmax_combine)
            tl.store(result_ptr + row, token)
    else:
        if tl.program_id(0) == 0:
            values = tl.load(partial_max_ptr + block, mask=valid, other=-float("inf"))
            tokens = tl.load(partial_index_ptr + block, mask=valid, other=VOCAB_SIZE)
            _, token = tl.reduce((values, tokens), 0, argmax_combine)
            tl.store(result_ptr, token)


__all__ = [
    "argmax_combine",
    "two_pass_argmax_finalize_kernel",
    "two_pass_argmax_partials_kernel",
]
