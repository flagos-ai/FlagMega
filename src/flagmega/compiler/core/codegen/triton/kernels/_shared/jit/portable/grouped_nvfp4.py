# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton JIT helpers for indirect-bank NVFP4 grouped matmul."""

import triton
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_experts import decode_e2m1


@triton.jit
def nvfp4_grouped_mma_tile(
    source_ptr,
    output_ptr,
    slots_ptr,
    resident_base,
    stage_base,
    cold_base,
    pair_buf,
    n_found,
    first_pair,
    t0_any,
    t0_route,
    col_base,
    COMPONENT_OFFSET: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    ROUTES: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    N_PER_CTA: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    SOURCE_IS_3D: tl.constexpr,
    SRC_TOK_STRIDE: tl.constexpr,
    SRC_ROUTE_STRIDE: tl.constexpr,
    OUT_TOK_STRIDE: tl.constexpr,
    OUT_ROUTE_STRIDE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    slot_off = tl.load(slots_ptr + first_pair)
    is_cold = slot_off < 0
    cold_ptr = tl.where(t0_any, stage_base + t0_route.to(tl.int64) * SLOT_BYTES, cold_base + (~slot_off))
    base_ptr = tl.where(is_cold, cold_ptr, resident_base + slot_off) + COMPONENT_OFFSET
    code_bytes: tl.constexpr = WIDTH * (K // 2)
    scale_bytes: tl.constexpr = WIDTH * (K // 16)
    gscale = tl.load((base_ptr + code_bytes + scale_bytes).to(tl.pointer_type(tl.float32)))

    bm_idx = tl.arange(0, TILE_M)
    m_mask = bm_idx < n_found
    tok = pair_buf // ROUTES
    route = pair_buf % ROUTES
    if SOURCE_IS_3D:
        a_base = (
            source_ptr
            + tok[:, None].to(tl.int64) * SRC_TOK_STRIDE
            + route[:, None].to(tl.int64) * SRC_ROUTE_STRIDE
        )
    else:
        a_base = source_ptr + tok[:, None].to(tl.int64) * SRC_TOK_STRIDE
    out_base = (
        output_ptr
        + tok[:, None].to(tl.int64) * OUT_TOK_STRIDE
        + route[:, None].to(tl.int64) * OUT_ROUTE_STRIDE
    )

    k_idx = tl.arange(0, TILE_K)
    half_idx = tl.arange(0, TILE_K // 2)
    scale_idx = tl.arange(0, TILE_K // 16)
    n_idx = tl.arange(0, TILE_N)
    for ni in tl.range(0, N_PER_CTA):
        col = col_base + ni * TILE_N + n_idx
        col_mask = col < WIDTH
        acc = tl.zeros((TILE_M, TILE_N), tl.float32)
        w_row_code = base_ptr + col[:, None].to(tl.int64) * (K // 2)
        w_row_scale = base_ptr + code_bytes + col[:, None].to(tl.int64) * (K // 16)
        for start in tl.range(0, K, TILE_K, num_stages=NUM_STAGES):
            k = start + k_idx
            k_mask = k < K
            a = tl.load(a_base + k[None, :], m_mask[:, None] & k_mask[None, :], other=0.0).to(tl.bfloat16)
            half_col = (start // 2) + half_idx
            half_live = col_mask[:, None] & (half_col[None, :] < (K // 2))
            packed = tl.load(w_row_code + half_col[None, :], half_live, other=0).to(tl.int32)
            s_col = (start // 16) + scale_idx
            s_live = col_mask[:, None] & (s_col[None, :] < (K // 16))
            scale_raw = (
                tl.load(w_row_scale + s_col[None, :], s_live, other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float16)
            )
            scale_half = tl.reshape(
                tl.broadcast_to(scale_raw[:, :, None], (TILE_N, TILE_K // 16, 8)),
                (TILE_N, TILE_K // 2),
            )
            w_lo = (decode_e2m1(packed & 15).to(tl.float16) * scale_half).to(tl.bfloat16)
            w_hi = (decode_e2m1((packed >> 4) & 15).to(tl.float16) * scale_half).to(tl.bfloat16)
            w = tl.trans(tl.reshape(tl.join(w_lo, w_hi), (TILE_N, TILE_K)))
            acc = tl.dot(a, w, acc=acc)
        tl.store(out_base + col[None, :], (acc * gscale).to(OUT_DTYPE), m_mask[:, None] & col_mask[None, :])


@triton.jit
def nvfp4_grouped_gemv_tile(
    source_ptr,
    output_ptr,
    base_ptr,
    token,
    route,
    col,
    col_mask,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    SOURCE_IS_3D: tl.constexpr,
    SRC_TOK_STRIDE: tl.constexpr,
    SRC_ROUTE_STRIDE: tl.constexpr,
    OUT_TOK_STRIDE: tl.constexpr,
    OUT_ROUTE_STRIDE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    code_bytes: tl.constexpr = WIDTH * (K // 2)
    scale_bytes: tl.constexpr = WIDTH * (K // 16)
    gscale = tl.load((base_ptr + code_bytes + scale_bytes).to(tl.pointer_type(tl.float32)))
    if SOURCE_IS_3D:
        x_base = source_ptr + token.to(tl.int64) * SRC_TOK_STRIDE + route.to(tl.int64) * SRC_ROUTE_STRIDE
    else:
        x_base = source_ptr + token.to(tl.int64) * SRC_TOK_STRIDE
    pair = tl.arange(0, TILE_K // 2)
    g_idx = tl.arange(0, TILE_K // 16)
    acc = tl.zeros((TILE_N, TILE_K // 2), tl.float32)
    for start in tl.range(0, K, TILE_K):
        k_even = start + pair * 2
        valid_pair = k_even < K
        x_lo = tl.load(x_base + k_even, valid_pair, other=0.0).to(tl.float32)
        x_hi = tl.load(x_base + k_even + 1, valid_pair, other=0.0).to(tl.float32)
        live = col_mask[:, None] & valid_pair[None, :]
        byte = tl.load(base_ptr + col[:, None].to(tl.int64) * (K // 2) + (k_even // 2)[None, :], live, other=0).to(
            tl.int32
        )
        s_col = (start // 16) + g_idx
        s_live = col_mask[:, None] & (s_col[None, :] < (K // 16))
        s_raw = (
            tl.load(
                base_ptr + code_bytes + col[:, None].to(tl.int64) * (K // 16) + s_col[None, :],
                s_live,
                other=0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
        )
        s = tl.reshape(
            tl.broadcast_to(s_raw[:, :, None], (TILE_N, TILE_K // 16, 8)),
            (TILE_N, TILE_K // 2),
        )
        acc += x_lo[None, :] * (decode_e2m1(byte & 15) * s) + x_hi[None, :] * (decode_e2m1((byte >> 4) & 15) * s)
    out_base = output_ptr + token.to(tl.int64) * OUT_TOK_STRIDE + route.to(tl.int64) * OUT_ROUTE_STRIDE
    tl.store(out_base + col, (tl.sum(acc, 1) * gscale).to(OUT_DTYPE), col_mask)
