# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable scaled dot-product attention Triton kernel."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def sdpa_portable_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    output_ptr,
    q_tokens,
    kv_tokens,
    prefix_tokens,
    prefix_key_ptr,
    prefix_value_ptr,
    prefix_bounds_ptr,
    QUERY_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_D: tl.constexpr,
    TILE_KV: tl.constexpr,
    SCALE: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_PREFIX: tl.constexpr,
    HAS_PREFIX_BOUNDS: tl.constexpr,
    PREFIX_CAP: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    for task in tl.range(tl.program_id(0), q_tokens * QUERY_HEADS, tl.num_programs(0)):
        token = task // QUERY_HEADS
        head = task % QUERY_HEADS
        kv_head = head // (QUERY_HEADS // KV_HEADS)
        n_len = kv_tokens
        dim = tl.arange(0, TILE_D)
        d_mask = dim < HEAD_DIM
        q = tl.load(
            query_ptr + (token * QUERY_HEADS + head) * HEAD_DIM + dim,
            d_mask,
            other=0,
        ).to(tl.float32)
        row = tl.arange(0, TILE_KV)
        limit = n_len - q_tokens + token + 1 if CAUSAL else n_len
        maximum = -float("inf")
        denom = 0.0
        acc = tl.zeros((TILE_D,), tl.float32)
        if HAS_PREFIX:
            if HAS_PREFIX_BOUNDS:
                p_start = tl.load(prefix_bounds_ptr + 0)
                p_limit = tl.load(prefix_bounds_ptr + 1)
                p_len = tl.maximum(p_limit - p_start, 0)
            else:
                p_len = prefix_tokens
            for begin in tl.range(0, p_len, TILE_KV):
                pos = begin + row
                valid = pos < p_len
                if HAS_PREFIX_BOUNDS:
                    slot = (p_start + pos) % PREFIX_CAP
                    kv_addr = (slot * KV_HEADS + kv_head)[:, None] * HEAD_DIM + dim[None, :]
                else:
                    kv_addr = (pos * KV_HEADS + kv_head)[:, None] * HEAD_DIM + dim[None, :]
                kv_mask = valid[:, None] & d_mask[None, :]
                k = tl.load(prefix_key_ptr + kv_addr, kv_mask, other=0).to(tl.float32)
                v = tl.load(prefix_value_ptr + kv_addr, kv_mask, other=0).to(tl.float32)
                scores = tl.where(valid, tl.sum(k * q[None, :], 1) * SCALE, -float("inf"))
                new_max = tl.maximum(maximum, tl.max(scores, 0))
                safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
                alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe_max))
                probs = tl.where(valid, tl.exp(scores - safe_max), 0.0)
                denom = denom * alpha + tl.sum(probs, 0)
                acc = acc * alpha + tl.sum(probs[:, None] * v, 0)
                maximum = new_max
        for begin in tl.range(0, limit, TILE_KV):
            pos = begin + row
            valid = pos < limit
            kv_addr = (pos * KV_HEADS + kv_head)[:, None] * HEAD_DIM + dim[None, :]
            kv_mask = valid[:, None] & d_mask[None, :]
            k = tl.load(key_ptr + kv_addr, kv_mask, other=0).to(tl.float32)
            v = tl.load(value_ptr + kv_addr, kv_mask, other=0).to(tl.float32)
            scores = tl.sum(k * q[None, :], 1) * SCALE
            scores = tl.where(valid, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 0))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.where(maximum == -float("inf"), 0.0, tl.exp(maximum - safe_max))
            probs = tl.where(valid, tl.exp(scores - safe_max), 0.0)
            denom = denom * alpha + tl.sum(probs, 0)
            acc = acc * alpha + tl.sum(probs[:, None] * v, 0)
            maximum = new_max
        inv_d = tl.where(denom > 0.0, 1.0 / denom, 0.0)
        tl.store(
            output_ptr + (token * QUERY_HEADS + head) * HEAD_DIM + dim,
            (acc * inv_d).to(OUT_DTYPE),
            d_mask,
        )


__all__ = ["sdpa_portable_kernel"]
