# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Parallel stable expert selection from a single softmax group."""

import triton
import triton.language as tl


@triton.jit
def softmax_topk(
    logits, indices, weights, expert, route, EXPERTS: tl.constexpr, TOP_K: tl.constexpr,
    ROUTE_TILE: tl.constexpr, NORMALIZE: tl.constexpr, SCALE: tl.constexpr,
):
    live = expert < EXPERTS
    raw = tl.load(logits, live, other=-float("inf")).to(tl.float32)
    peak = tl.max(raw, 0)
    exp = tl.where(live, tl.exp(raw - peak), 0.0)
    score = exp / tl.sum(exp, 0)

    # Softmax scores are nonnegative. Rank by their exact FP32 bits, then by
    # decreasing inverse expert ID so an exact tie selects the smallest ID.
    score_bits = score.to(tl.uint32, bitcast=True).to(tl.uint64)
    inverse_id = (EXPERTS - expert).to(tl.uint64)
    rank = tl.where(live & (score >= 0.0), (score_bits << 32) | inverse_id, 0)
    best = tl.topk(rank, ROUTE_TILE)
    selected = EXPERTS - best.to(tl.uint32).to(tl.int32)
    probability = (best >> 32).to(tl.uint32).to(tl.float32, bitcast=True)

    if NORMALIZE:
        # Retain the serial FP32 addition order of the portable route operation.
        total = 0.0
        for i in tl.static_range(TOP_K):
            lane = tl.full((1,), i, tl.int32)
            total += tl.sum(tl.gather(probability, lane, 0), 0)
        probability = probability / tl.where(total != 0.0, total, 1.0)

    tl.store(indices, selected, route < TOP_K)
    tl.store(weights, probability * SCALE, route < TOP_K)
