# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton kernel for fused SwiGLU."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(
    source_ptr,
    result_ptr,
    rows,
    HALF: tl.constexpr,
    FULL_W: tl.constexpr,
    TILE_N: tl.constexpr,
    TILES_PER_ROW: tl.constexpr,
    GATE_OFFSET: tl.constexpr,
    UP_OFFSET: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    scales=None,
):
    pid = tl.program_id(0)
    row = pid // TILES_PER_ROW
    tile = pid % TILES_PER_ROW
    if row < rows:
        col = tile * TILE_N + tl.arange(0, TILE_N)
        mask = col < HALF
        src = source_ptr + row.to(tl.int64) * FULL_W
        gate = tl.load(src + GATE_OFFSET + col, mask=mask, other=0.0)
        up = tl.load(src + UP_OFFSET + col, mask=mask, other=0.0)
        if scales is not None:
            gate = (gate * tl.load(scales + GATE_OFFSET + col, mask=mask, other=0.0)).to(OUT_DTYPE)
            up = (up * tl.load(scales + UP_OFFSET + col, mask=mask, other=0.0)).to(OUT_DTYPE)
        gf = gate.to(tl.float32)
        act = (gf * tl.sigmoid(gf)).to(OUT_DTYPE)
        out = (act * up).to(OUT_DTYPE)
        tl.store(result_ptr + row.to(tl.int64) * HALF + col, out, mask=mask)


__all__ = ["swiglu_kernel"]
