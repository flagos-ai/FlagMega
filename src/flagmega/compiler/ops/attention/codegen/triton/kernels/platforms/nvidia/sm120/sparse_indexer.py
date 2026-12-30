# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 two-phase parallel paged sparse index selection (score + top-k) for M <= 16."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def sm120_sparse_index_score(
    Query, Cache, Pages, Slots, Norm, RankKeys, tokens, layer,
    q_stride_t: tl.constexpr, q_stride_h: tl.constexpr,
    c_stride_p: tl.constexpr, c_stride_l: tl.constexpr, c_stride_s: tl.constexpr,
    HEADS: tl.constexpr, HEADS_PAD: tl.constexpr, WIDTH: tl.constexpr, TILE_D: tl.constexpr,
    TILE_P: tl.constexpr, BLOCK: tl.constexpr, POOL: tl.constexpr, POOLED: tl.constexpr,
    BUDGET: tl.constexpr, Q_BLOCK: tl.constexpr, ROTARY: tl.constexpr,
    THETA: tl.constexpr, EPSILON: tl.constexpr, MAX_GROUPS: tl.constexpr,
    CACHE_DTYPE: tl.constexpr,
):
    """Score paged key groups in parallel across CTAs for each active token (M <= 16)."""
    token = tl.program_id(1)
    if token >= tokens:
        return
    base = tl.load(Slots).to(tl.int32)
    prefix = base + token + 1
    own = prefix // POOL
    if own * POOL <= BUDGET:
        return
    row_first = (token // Q_BLOCK) * Q_BLOCK
    row_limit = tl.minimum(row_first + Q_BLOCK, tokens)
    groups = (base + row_limit) // POOL
    dims = tl.arange(0, TILE_D)
    d_valid = dims < WIDTH
    paired = (dims + ROTARY // 2) % ROTARY
    frequency = tl.exp(tl.log(1.0 / THETA) * ((dims % (ROTARY // 2)) * (2.0 / ROTARY)))
    gamma = 1.0 + tl.load(Norm + dims, d_valid, other=0.0).to(tl.float32)
    other_gamma = 1.0 + tl.load(Norm + paired, dims < ROTARY, other=0.0).to(tl.float32)
    sign = tl.where(dims < ROTARY // 2, -1.0, 1.0)
    row_count = (row_limit - row_first).to(tl.float32)
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    p_idx = tl.arange(0, TILE_P)
    rk_base = RankKeys + token.to(tl.int64) * MAX_GROUPS
    for start in tl.range(pid * TILE_P, groups, num_ctas * TILE_P):
        group = start + p_idx
        valid_g = group < groups
        first = group * POOL
        live = valid_g[:, None] & d_valid[None, :]
        if POOLED:
            page = tl.load(Pages + first // BLOCK, valid_g, other=0).to(tl.int64)
            origin = page * c_stride_p + layer.to(tl.int64) * c_stride_l
            data = origin + ((first % BLOCK) // POOL) * c_stride_s
            key = tl.load(Cache + data[:, None] + dims[None, :], live, other=0).to(tl.float32)
            partner = tl.load(Cache + data[:, None] + paired[None, :], live, other=0).to(tl.float32)
        else:
            key = tl.zeros((TILE_P, TILE_D), tl.float32)
            partner = tl.zeros((TILE_P, TILE_D), tl.float32)
            for offset in tl.static_range(POOL):
                pos = first + offset
                page = tl.load(Pages + pos // BLOCK, valid_g, other=0).to(tl.int64)
                data = page * c_stride_p + layer.to(tl.int64) * c_stride_l + (pos % BLOCK) * c_stride_s
                key += tl.load(Cache + data[:, None] + dims[None, :], live, other=0).to(tl.float32)
                partner += tl.load(Cache + data[:, None] + paired[None, :], live, other=0).to(tl.float32)
            key = (key * (1.0 / POOL)).to(CACHE_DTYPE).to(tl.float32)
            partner = (partner * (1.0 / POOL)).to(CACHE_DTYPE).to(tl.float32)
        rms = tl.rsqrt(tl.sum(key * key, 1) / WIDTH + EPSILON)
        key = (key * rms[:, None] * gamma[None, :]).to(CACHE_DTYPE).to(tl.float32)
        partner = (partner * rms[:, None] * other_gamma[None, :]).to(CACHE_DTYPE).to(tl.float32)
        phase = first[:, None] * frequency[None, :]
        rotated = key * tl.cos(phase) + partner * sign[None, :] * tl.sin(phase)
        key = tl.where(dims[None, :] < ROTARY, rotated.to(CACHE_DTYPE).to(tl.float32), key)
        score = tl.zeros((TILE_P,), tl.float32)
        for h in tl.static_range(HEADS):
            q_h = tl.zeros((TILE_D,), tl.float32)
            for row in tl.range(row_first, row_limit):
                q_h += tl.load(
                    Query + row.to(tl.int64) * q_stride_t + h * q_stride_h + dims,
                    d_valid, other=0.0,
                ).to(tl.float32)
            q_h = q_h / row_count
            score += tl.maximum(tl.sum(key * q_h[None, :], axis=1), 0.0)
        score_bits = score.to(tl.int32, bitcast=True)
        ordered = tl.where(score_bits < 0, score_bits ^ 0x7FFFFFFF, score_bits)
        inv_group = (0x7FFFFFFF - group.to(tl.int32)).to(tl.int64)
        packed = ((ordered.to(tl.int64) + 1) << 32) | inv_group
        tl.store(rk_base + group, packed, valid_g)


@triton.jit
def sm120_sparse_index_topk(
    Slots, RankKeys, Result, tokens,
    POOL: tl.constexpr, BUDGET: tl.constexpr, Q_BLOCK: tl.constexpr,
    K_GROUPS: tl.constexpr, K_PAD: tl.constexpr, TILE_OUT: tl.constexpr, MAX_GROUPS: tl.constexpr,
):
    """Select top-K paged key groups from parallel-scored rank keys."""
    token = tl.program_id(0)
    if token >= tokens:
        return
    base = tl.load(Slots).to(tl.int32)
    prefix = base + token + 1
    own = prefix // POOL
    tail = prefix % POOL
    indices = Result + token.to(tl.int64) * (BUDGET + POOL - 1)
    lanes = tl.arange(0, TILE_OUT)
    if own * POOL <= BUDGET:
        tl.store(indices + lanes, tl.where(lanes < prefix, lanes, -1), lanes < BUDGET + POOL - 1)
        return
    tl.store(
        indices + lanes,
        tl.where(lanes - BUDGET < tail, own * POOL + lanes - BUDGET, -1),
        (lanes >= BUDGET) & (lanes < BUDGET + POOL - 1),
    )
    row_first = (token // Q_BLOCK) * Q_BLOCK
    row_limit = tl.minimum(row_first + Q_BLOCK, tokens)
    groups = (base + row_limit) // POOL
    rk_base = RankKeys + token.to(tl.int64) * MAX_GROUPS
    ranks = tl.arange(0, K_PAD)
    top_keys = tl.zeros((K_PAD,), tl.int64)
    for chunk_start in tl.range(0, groups, K_PAD):
        g = chunk_start + ranks
        cand = tl.load(rk_base + g, g < groups, other=0)
        cand_asc = tl.sort(cand, descending=False)
        top_keys = tl.sort(tl.maximum(top_keys, cand_asc), descending=True)
    best_groups = (0x7FFFFFFF - (top_keys & 0x7FFFFFFF)).to(tl.int32)
    valid_rank = (ranks < K_GROUPS) & (top_keys != 0)
    for offset in tl.static_range(POOL):
        tl.store(
            indices + ranks * POOL + offset,
            tl.where(best_groups < own, best_groups * POOL + offset, -1),
            mask=valid_rank,
        )
