# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernels for fused gated residual add and gated residual norm."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def gated_residual_add_kernel(
    res_ptr,
    branch_ptr,
    gate_ptr,
    result_ptr,
    rows,
    WIDTH: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
    OUTER_MODE: tl.constexpr,
    HIDDEN: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_COL_OFFSET: tl.constexpr,
    HAS_GATE_SCALE: tl.constexpr,
    GATE_IN_SCALE: tl.constexpr,
    GATE_OUT_SCALE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // TILES_PER_ROW
    tile = pid % TILES_PER_ROW
    if row < rows:
        col = tile * TILE_N + tl.arange(0, TILE_N)
        mask = col < WIDTH
        off = row.to(tl.int64) * WIDTH + col
        res = tl.load(res_ptr + off, mask=mask, other=0.0)
        if OUTER_MODE:
            c = col // HIDDEN
            h = col % HIDDEN
            br = tl.load(branch_ptr + row.to(tl.int64) * HIDDEN + h, mask=mask, other=0.0)
            gate = tl.load(
                gate_ptr + row.to(tl.int64) * GATE_STRIDE + GATE_COL_OFFSET + c,
                mask=mask,
                other=0.0,
            )
            if HAS_GATE_SCALE:
                gate = (tl.sigmoid(gate.to(tl.float32) * GATE_IN_SCALE) * GATE_OUT_SCALE).to(OUT_DTYPE)
        else:
            br = tl.load(branch_ptr + off, mask=mask, other=0.0)
            gate = tl.load(gate_ptr + col, mask=mask, other=0.0)
        out = (res + (br * gate).to(OUT_DTYPE)).to(OUT_DTYPE)
        tl.store(result_ptr + off, out, mask=mask)


@triton.jit
def gated_residual_norm_kernel(
    res_ptr,
    branch_ptr,
    gate_ptr,
    scale_ptr,
    bias_ptr,
    out_res_ptr,
    out_norm_ptr,
    rows,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
    EPSILON: tl.constexpr,
    USE_MEAN: tl.constexpr,
    ROUND_BEFORE_SCALE: tl.constexpr,
    RES_DTYPE: tl.constexpr,
    NORM_DTYPE: tl.constexpr,
):
    row = tl.program_id(0)
    if row < rows:
        col = tl.arange(0, TILE)
        mask = col < WIDTH
        off = row.to(tl.int64) * WIDTH + col
        res = tl.load(res_ptr + off, mask=mask, other=0.0)
        br = tl.load(branch_ptr + off, mask=mask, other=0.0)
        gate = tl.load(gate_ptr + col, mask=mask, other=0.0)
        new_res = (res + (br * gate).to(RES_DTYPE)).to(RES_DTYPE)
        tl.store(out_res_ptr + off, new_res, mask=mask)
        val = new_res.to(tl.float32)
        mean = tl.sum(tl.where(mask, val, 0.0), axis=0) / WIDTH if USE_MEAN else 0.0
        diff = tl.where(mask, val - mean, 0.0)
        inv = tl.rsqrt(tl.sum(diff * diff, axis=0) / WIDTH + EPSILON)
        scale = tl.load(scale_ptr + col, mask=mask, other=0.0).to(tl.float32)
        bias = tl.load(bias_ptr + col, mask=mask, other=0.0).to(tl.float32)
        if ROUND_BEFORE_SCALE:
            norm = ((val - mean) * inv).to(NORM_DTYPE).to(tl.float32)
            out = (norm * scale + bias).to(NORM_DTYPE)
        else:
            out = (((val - mean) * inv) * scale + bias).to(NORM_DTYPE)
        tl.store(out_norm_ptr + off, out, mask=mask)


__all__ = ["gated_residual_add_kernel", "gated_residual_norm_kernel"]
