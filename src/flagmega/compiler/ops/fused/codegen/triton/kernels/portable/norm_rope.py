# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernel for fused RMSNorm + RoPE."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def norm_rope_kernel(
    value_ptr,
    weight_ptr,
    table_ptr,
    result_ptr,
    rows,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF: tl.constexpr,
    TAIL_DIM: tl.constexpr,
    TILE_TAIL: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_HALF: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    EPSILON: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    PACKED_BF16_INTERLEAVED: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
    NORM_DTYPE: tl.constexpr,
    ROPE_IN_DTYPE: tl.constexpr,
    ROPE_OUT_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    j = tl.arange(0, TILE_HALF)
    j_mask = j < HALF
    if INTERLEAVED:
        wa = (tl.load(weight_ptr + j * 2, mask=j_mask, other=0.0).to(tl.float32) + WEIGHT_BIAS).to(NORM_DTYPE)
        wb = (tl.load(weight_ptr + j * 2 + 1, mask=j_mask, other=0.0).to(tl.float32) + WEIGHT_BIAS).to(NORM_DTYPE)
    else:
        wa = (tl.load(weight_ptr + j, mask=j_mask, other=0.0).to(tl.float32) + WEIGHT_BIAS).to(NORM_DTYPE)
        wb = (tl.load(weight_ptr + HALF + j, mask=j_mask, other=0.0).to(tl.float32) + WEIGHT_BIAS).to(NORM_DTYPE)
    if TAIL_DIM:
        t = tl.arange(0, TILE_TAIL)
        t_mask = t < TAIL_DIM
        wt = (tl.load(weight_ptr + ROTARY_DIM + t, mask=t_mask, other=0.0).to(tl.float32) + WEIGHT_BIAS).to(
            NORM_DTYPE,
        )
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        t_base = table_ptr + row.to(tl.int64) * TABLE_ROW_STRIDE
        cos = tl.load(t_base + j, mask=j_mask, other=0.0).to(WORK_DTYPE)
        sin = tl.load(t_base + HALF + j, mask=j_mask, other=0.0).to(WORK_DTYPE)
        for h0 in tl.range(0, HEADS, TILE_H):
            h = h0 + tl.arange(0, TILE_H)
            mask = (h[:, None] < HEADS) & j_mask[None, :]
            if PACKED_BF16_INTERLEAVED:
                v32 = value_ptr.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * (ROW_STRIDE // 2)
                o32 = result_ptr.to(tl.pointer_type(tl.int32)) + row.to(tl.int64) * (OUT_ROW_STRIDE // 2)
                off32 = h[:, None] * (HEAD_STRIDE // 2) + j[None, :]
                pair = tl.load(v32 + off32, mask=mask, other=0)
                a = (pair & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
                b = (pair >> 16).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
            else:
                v_base = value_ptr + row.to(tl.int64) * ROW_STRIDE
                o_base = result_ptr + row.to(tl.int64) * OUT_ROW_STRIDE
                if INTERLEAVED:
                    a_off = h[:, None] * HEAD_STRIDE + j[None, :] * 2
                    b_off = a_off + 1
                else:
                    a_off = h[:, None] * HEAD_STRIDE + j[None, :]
                    b_off = a_off + HALF
                a = tl.load(v_base + a_off, mask=mask, other=0.0).to(tl.float32)
                b = tl.load(v_base + b_off, mask=mask, other=0.0).to(tl.float32)
                if TAIL_DIM:
                    tail_mask = (h[:, None] < HEADS) & t_mask[None, :]
                    t_off = h[:, None] * HEAD_STRIDE + ROTARY_DIM + t[None, :]
                    tail = tl.load(v_base + t_off, mask=tail_mask, other=0.0).to(tl.float32)
            if TAIL_DIM:
                sq = tl.sum(tl.where(j_mask[None, :], a * a + b * b, 0.0), axis=1) + tl.sum(
                    tl.where(t_mask[None, :], tail * tail, 0.0),
                    axis=1,
                )
            else:
                sq = tl.sum(tl.where(j_mask[None, :], a * a + b * b, 0.0), axis=1)
            inv = tl.rsqrt(sq / HEAD_DIM + EPSILON)[:, None]
            na = ((a * inv).to(NORM_DTYPE) * wa[None, :]).to(ROPE_IN_DTYPE).to(WORK_DTYPE)
            nb = ((b * inv).to(NORM_DTYPE) * wb[None, :]).to(ROPE_IN_DTYPE).to(WORK_DTYPE)
            if PACKED_BF16_INTERLEAVED:
                r16 = (
                    (na * cos[None, :] - nb * sin[None, :])
                    .to(tl.bfloat16)
                    .to(tl.int16, bitcast=True)
                    .to(tl.int32)
                    & 0xFFFF
                )
                i16 = (
                    (nb * cos[None, :] + na * sin[None, :])
                    .to(tl.bfloat16)
                    .to(tl.int16, bitcast=True)
                    .to(tl.int32)
                    & 0xFFFF
                )
                tl.store(o32 + off32, r16 | (i16 << 16), mask=mask)
            else:
                real = (na * cos[None, :] - nb * sin[None, :]).to(ROPE_OUT_DTYPE).to(OUT_DTYPE)
                imag = (nb * cos[None, :] + na * sin[None, :]).to(ROPE_OUT_DTYPE).to(OUT_DTYPE)
                tl.store(o_base + a_off, real, mask=mask)
                tl.store(o_base + b_off, imag, mask=mask)
                if TAIL_DIM:
                    ntail = ((tail * inv).to(NORM_DTYPE) * wt[None, :]).to(ROPE_IN_DTYPE).to(OUT_DTYPE)
                    tl.store(o_base + t_off, ntail, mask=tail_mask)


__all__ = ["norm_rope_kernel"]
