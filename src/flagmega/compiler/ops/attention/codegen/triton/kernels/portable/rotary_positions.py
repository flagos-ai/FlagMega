# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernels for rotary position tables and standalone RoPE."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def rotary_positions_kernel(
    positions_ptr,
    cos_ptr,
    sin_ptr,
    rows,
    table_ptr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    THETA: tl.constexpr,
    SCALE: tl.constexpr,
    ACCURATE: tl.constexpr,
    HAS_TABLE: tl.constexpr,
    POSITIONS_IN_TABLE: tl.constexpr,
    FREQUENCIES: tl.constexpr,
):
    # Stride the row range so the kernel also covers every row when it runs
    # inside a fixed tile-grid program as a device function.
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        column = tl.arange(0, TILE)
        position = tl.load(positions_ptr + row)
        if HAS_TABLE:
            valid = (position >= 0) & (position < POSITIONS_IN_TABLE)
            tl.device_assert(valid, "rotary position outside cache")
            offset = position.to(tl.int64) * (2 * WIDTH) + column
            cosine = tl.load(table_ptr + offset, (column < WIDTH) & valid, other=0)
            sine = tl.load(table_ptr + offset + WIDTH, (column < WIDTH) & valid, other=0)
        else:
            index = column % (WIDTH // 2)
            if len(FREQUENCIES) > 0:
                frequency = tl.full((TILE,), 0, tl.float32)
                for i in tl.static_range(len(FREQUENCIES)):
                    frequency = tl.where(index == i, FREQUENCIES[i], frequency)
            elif ACCURATE:
                frequency = 1.0 / tl.exp(tl.log(THETA) * (index.to(tl.float32) * (2.0 / WIDTH)))
            else:
                frequency = tl.exp(tl.log(THETA) * (index.to(tl.float32) * (-2.0 / WIDTH)))
            angle = position.to(tl.float32) * frequency
            cosine = tl.cos(angle) * SCALE
            sine = tl.sin(angle) * SCALE
        output = row * WIDTH + column
        tl.store(cos_ptr + output, cosine, column < WIDTH)
        tl.store(sin_ptr + output, sine, column < WIDTH)


@triton.jit
def rope_portable_kernel(
    value_ptr,
    table_ptr,
    result_ptr,
    rows,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    TAIL_DIM: tl.constexpr,
    TILE_TAIL: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_HALF: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    TABLE_ROW_STRIDE: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    PACKED_BF16_INTERLEAVED: tl.constexpr,
    WORK_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    h = tl.arange(0, TILE_H)
    h_mask = h < HEADS
    j = tl.arange(0, TILE_HALF)
    j_mask = j < HALF
    mask = h_mask[:, None] & j_mask[None, :]
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        t_base = table_ptr + row * TABLE_ROW_STRIDE
        cos = tl.load(t_base + j, mask=j_mask, other=0.0).to(WORK_DTYPE)
        sin = tl.load(t_base + HALF + j, mask=j_mask, other=0.0).to(WORK_DTYPE)
        if PACKED_BF16_INTERLEAVED:
            v32 = value_ptr.to(tl.pointer_type(tl.int32)) + row * (ROW_STRIDE // 2)
            o32 = result_ptr.to(tl.pointer_type(tl.int32)) + row * (OUT_ROW_STRIDE // 2)
            off32 = h[:, None] * (HEAD_STRIDE // 2) + j[None, :]
            pair = tl.load(v32 + off32, mask=mask, other=0)
            a = (pair & 0xFFFF).to(tl.int16).to(OUT_DTYPE, bitcast=True).to(WORK_DTYPE)
            b = (pair >> 16).to(tl.int16).to(OUT_DTYPE, bitcast=True).to(WORK_DTYPE)
            r16 = (a * cos[None, :] - b * sin[None, :]).to(OUT_DTYPE).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            i16 = (b * cos[None, :] + a * sin[None, :]).to(OUT_DTYPE).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            tl.store(o32 + off32, r16 | (i16 << 16), mask=mask)
        else:
            v_base = value_ptr + row * ROW_STRIDE
            o_base = result_ptr + row * OUT_ROW_STRIDE
            if INTERLEAVED:
                a_off = h[:, None] * HEAD_STRIDE + j[None, :] * 2
                b_off = a_off + 1
            else:
                a_off = h[:, None] * HEAD_STRIDE + j[None, :]
                b_off = a_off + HALF
            a = tl.load(v_base + a_off, mask=mask, other=0.0).to(WORK_DTYPE)
            b = tl.load(v_base + b_off, mask=mask, other=0.0).to(WORK_DTYPE)
            real = (a * cos[None, :] - b * sin[None, :]).to(OUT_DTYPE)
            imag = (b * cos[None, :] + a * sin[None, :]).to(OUT_DTYPE)
            tl.store(o_base + a_off, real, mask=mask)
            tl.store(o_base + b_off, imag, mask=mask)
            if TAIL_DIM:
                t = tl.arange(0, TILE_TAIL)
                t_mask = h_mask[:, None] & (t[None, :] < TAIL_DIM)
                t_off = h[:, None] * HEAD_STRIDE + ROTARY_DIM + t[None, :]
                tl.store(o_base + t_off, tl.load(v_base + t_off, mask=t_mask, other=0.0), mask=t_mask)


__all__ = ["rope_portable_kernel", "rotary_positions_kernel"]
