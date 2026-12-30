# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Q6_K BF16 Tensor Core MMA Triton kernel."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def q6_k_mma_kernel(
    source_ptr,
    weight_ptr,
    output_ptr,
    tokens,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_N: tl.constexpr,
    SOURCE_ROW_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
):
    base = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    tiles_m = tl.cdiv(tokens, TILE_M)
    group_m: tl.constexpr = 8
    num_in_group: tl.constexpr = group_m * TILES_N
    row_bytes: tl.constexpr = ((K + 255) // 256) * 210
    j = tl.arange(0, 32)
    hi_mask = j >= 16
    for task in tl.range(base, tiles_m * TILES_N, stride):
        gid = task // num_in_group
        first_m = gid * group_m
        gsm = tl.minimum(tiles_m - first_m, group_m)
        pm = first_m + (task % gsm)
        pn = (task % num_in_group) // gsm
        m = pm * TILE_M + tl.arange(0, TILE_M)
        n = pn * TILE_N + tl.arange(0, TILE_N)
        m_mask = m < tokens
        n_mask = n < WIDTH
        acc = tl.zeros((TILE_M, TILE_N), tl.float32)
        a_base = source_ptr + m[:, None].to(tl.int64) * SOURCE_ROW_STRIDE
        w_row = weight_ptr + n.to(tl.int64) * row_bytes
        for blk in tl.range(0, K // 256, num_stages=1):
            blk_base = w_row + blk * 210
            d = tl.load((blk_base + 208).to(tl.pointer_type(tl.float16)), n_mask, other=0).to(tl.float32)
            for half in tl.static_range(2):
                ql0 = tl.load(blk_base[:, None] + half * 64 + j[None, :], n_mask[:, None], other=0).to(tl.int32)
                ql1 = tl.load(blk_base[:, None] + half * 64 + 32 + j[None, :], n_mask[:, None], other=0).to(tl.int32)
                qh = tl.load(blk_base[:, None] + 128 + half * 32 + j[None, :], n_mask[:, None], other=0).to(tl.int32)
                sb = (blk_base + 192 + half * 8).to(tl.pointer_type(tl.int8))
                k0 = blk * 256 + half * 128
                s0 = tl.where(
                    hi_mask[None, :],
                    tl.load(sb + 1, n_mask, other=0).to(tl.float32)[:, None],
                    tl.load(sb + 0, n_mask, other=0).to(tl.float32)[:, None],
                )
                a0 = tl.load(a_base + k0 + j[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
                w0 = (d[:, None] * s0 * (((ql0 & 15) | ((qh & 3) << 4)) - 32).to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(a0, tl.trans(w0), acc=acc)
                s1 = tl.where(
                    hi_mask[None, :],
                    tl.load(sb + 3, n_mask, other=0).to(tl.float32)[:, None],
                    tl.load(sb + 2, n_mask, other=0).to(tl.float32)[:, None],
                )
                a1 = tl.load(a_base + k0 + 32 + j[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
                w1 = (d[:, None] * s1 * (((ql1 & 15) | (((qh >> 2) & 3) << 4)) - 32).to(tl.float32)).to(tl.bfloat16)
                acc = tl.dot(a1, tl.trans(w1), acc=acc)
                s2 = tl.where(
                    hi_mask[None, :],
                    tl.load(sb + 5, n_mask, other=0).to(tl.float32)[:, None],
                    tl.load(sb + 4, n_mask, other=0).to(tl.float32)[:, None],
                )
                a2 = tl.load(a_base + k0 + 64 + j[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
                w2 = (d[:, None] * s2 * ((((ql0 >> 4) & 15) | (((qh >> 4) & 3) << 4)) - 32).to(tl.float32)).to(
                    tl.bfloat16,
                )
                acc = tl.dot(a2, tl.trans(w2), acc=acc)
                s3 = tl.where(
                    hi_mask[None, :],
                    tl.load(sb + 7, n_mask, other=0).to(tl.float32)[:, None],
                    tl.load(sb + 6, n_mask, other=0).to(tl.float32)[:, None],
                )
                a3 = tl.load(a_base + k0 + 96 + j[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
                w3 = (d[:, None] * s3 * ((((ql1 >> 4) & 15) | (((qh >> 6) & 3) << 4)) - 32).to(tl.float32)).to(
                    tl.bfloat16,
                )
                acc = tl.dot(a3, tl.trans(w3), acc=acc)
        tl.store(
            output_ptr + m[:, None].to(tl.int64) * OUTPUT_ROW_STRIDE + n[None, :],
            acc.to(OUTPUT_DTYPE),
            m_mask[:, None] & n_mask[None, :],
        )


__all__ = ["q6_k_mma_kernel"]
