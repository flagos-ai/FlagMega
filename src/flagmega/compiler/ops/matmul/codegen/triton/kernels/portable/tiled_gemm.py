# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable tiled dense GEMM / narrow GEMV Triton kernel."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def tiled_gemm_kernel(
    source_ptr,
    weight_ptr,
    output_ptr,
    tokens,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    TILES_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    TRANSPOSE_B: tl.constexpr,
    USE_IEEE_FP32: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
    OUTPUT_DTYPE: tl.constexpr,
    SOURCE_ROW_STRIDE: tl.constexpr,
    SOURCE_COL_STRIDE: tl.constexpr,
    WEIGHT_ROW_STRIDE: tl.constexpr,
    WEIGHT_COL_STRIDE: tl.constexpr,
    OUTPUT_ROW_STRIDE: tl.constexpr,
    OUTPUT_COL_STRIDE: tl.constexpr,
):
    base = tl.program_id(0) + tl.num_programs(0) * (tl.program_id(1) + tl.num_programs(1) * tl.program_id(2))
    stride = tl.num_programs(0) * tl.num_programs(1) * tl.num_programs(2)
    k_idx = tl.arange(0, TILE_K)
    if TILE_M == 1:
        for task in tl.range(base, tokens * TILES_N, stride):
            m = task // TILES_N
            pn = task % TILES_N
            n = pn * TILE_N + tl.arange(0, TILE_N)
            n_mask = n < WIDTH
            acc = tl.zeros((TILE_N,), tl.float32)
            a_base = source_ptr + m.to(tl.int64) * SOURCE_ROW_STRIDE
            if TRANSPOSE_B:
                b_base = weight_ptr + n[:, None].to(tl.int64) * WEIGHT_ROW_STRIDE
            else:
                b_base = weight_ptr + n[:, None].to(tl.int64) * WEIGHT_COL_STRIDE
            for start in tl.range(0, K, TILE_K):
                k = start + k_idx
                k_mask = k < K
                a = tl.load(a_base + k.to(tl.int64) * SOURCE_COL_STRIDE, k_mask, other=0.0).to(tl.float32)
                if TRANSPOSE_B:
                    b = tl.load(
                        b_base + k[None, :].to(tl.int64) * WEIGHT_COL_STRIDE,
                        n_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                else:
                    b = tl.load(
                        b_base + k[None, :].to(tl.int64) * WEIGHT_ROW_STRIDE,
                        n_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                acc += tl.sum(a[None, :] * b, axis=1)
            tl.store(
                output_ptr + m.to(tl.int64) * OUTPUT_ROW_STRIDE + n.to(tl.int64) * OUTPUT_COL_STRIDE,
                acc.to(OUTPUT_DTYPE),
                n_mask,
            )
    else:
        tiles_m = tl.cdiv(tokens, TILE_M)
        for task in tl.range(base, tiles_m * TILES_N, stride):
            pm = task // TILES_N
            pn = task % TILES_N
            m = pm * TILE_M + tl.arange(0, TILE_M)
            n = pn * TILE_N + tl.arange(0, TILE_N)
            m_mask = m < tokens
            n_mask = n < WIDTH
            acc = tl.zeros((TILE_M, TILE_N), tl.float32)
            a_base = source_ptr + m[:, None].to(tl.int64) * SOURCE_ROW_STRIDE
            if TRANSPOSE_B:
                b_base = weight_ptr + n[:, None].to(tl.int64) * WEIGHT_ROW_STRIDE
            else:
                b_base = weight_ptr + n[None, :].to(tl.int64) * WEIGHT_COL_STRIDE
            for start in tl.range(0, K, TILE_K, num_stages=NUM_STAGES):
                k = start + k_idx
                k_mask = k < K
                a = tl.load(
                    a_base + k[None, :].to(tl.int64) * SOURCE_COL_STRIDE,
                    m_mask[:, None] & k_mask[None, :],
                    other=0.0,
                ).to(COMPUTE_DTYPE)
                if TRANSPOSE_B:
                    b_t = tl.load(
                        b_base + k[None, :].to(tl.int64) * WEIGHT_COL_STRIDE,
                        n_mask[:, None] & k_mask[None, :],
                        other=0.0,
                    ).to(COMPUTE_DTYPE)
                    b = tl.trans(b_t)
                else:
                    b = tl.load(
                        b_base + k[:, None].to(tl.int64) * WEIGHT_ROW_STRIDE,
                        k_mask[:, None] & n_mask[None, :],
                        other=0.0,
                    ).to(COMPUTE_DTYPE)
                acc = (
                    tl.dot(a, b, acc=acc, input_precision="ieee")
                    if USE_IEEE_FP32
                    else tl.dot(a, b, acc=acc)
                )
            tl.store(
                output_ptr + m[:, None].to(tl.int64) * OUTPUT_ROW_STRIDE + n[None, :].to(tl.int64) * OUTPUT_COL_STRIDE,
                acc.to(OUTPUT_DTYPE),
                m_mask[:, None] & n_mask[None, :],
            )


__all__ = ["tiled_gemm_kernel"]
