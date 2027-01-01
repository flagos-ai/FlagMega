# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Three-bit DP4A bounds for full-vocabulary verification."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _dp4a
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.verify_head_dp4a3 import (
    _argmax_pair,
    _head_code_index,
    _head_stat_index,
    _head_word3,
    _screen_half,
)


@tr.jit
def screen3_dp4a_m1(
    codes, stats, hi2, b5, scales, screened_upper, block_best_row,
    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, TILE_N: tl.constexpr,
):
    """Bound every full-vocabulary row using the high three bits for one hidden row."""
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
    rows = gpu.set_layout(tl.arange(0, TILE_N), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    pid = tl.program_id(0)
    tiles: tl.constexpr = tl.cdiv(N, TILE_N)
    stride: tl.constexpr = 8 * (K // 32)
    best = gpu.set_layout(tl.full((TILE_N,), -float("inf"), tl.float32), gpu.SlicedEncoding(1, layout))
    best_row = gpu.set_layout(tl.full((TILE_N,), N, tl.int32), gpu.SlicedEncoding(1, layout))
    for tile in tl.range(pid, tiles, CTAS, disable_licm=True):
        row = tile * TILE_N + rows
        valid = row < N
        dot = gpu.set_layout(tl.zeros((TILE_N, 32), tl.float32), layout)
        radius = dot
        for half in tl.static_range(K // 1024):
            block = half * 32 + lane
            # The explicit layout gives each lane four consecutive blocks.
            # Redirect tail rows to a valid aligned row before the vector loads.
            off = tl.where(valid, row, 0)[:, None] * (K // 32) + block[None, :]
            pair = tl.inline_asm_elementwise(
                "ld.global.cs.v2.u64 {$0, $1}, [$2];",
                "=l,=l,l,l", [hi2.to(tl.pointer_type(tl.uint64)) + off],
                dtype=tl.uint64, is_pure=True, pack=2,
            )
            third = tl.inline_asm_elementwise(
                "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
                "=r,=r,=r,=r,l,l,l,l", [b5 + off],
                dtype=tl.uint32, is_pure=True, pack=4,
            )
            scale = tl.load(scales + off, eviction_policy="evict_first").to(tl.float32)
            lo, hi = pair.to(tl.uint32), (pair >> 32).to(tl.uint32)
            accum = tl.zeros((TILE_N, 32), tl.int32)
            for g in tl.static_range(8):
                word = _head_word3(lo, hi, third, g).to(tl.int32)
                x = tl.load(codes + _head_code_index(block, g, 0))
                accum = _dp4a(word, x[None, :], accum)
            base = _head_stat_index(block, 0)
            d = tl.load(stats + base)
            bias = tl.load(stats + 3 * stride + base) * 15.5
            error = tl.load(stats + 2 * stride + base)
            center = tl.fma(accum.to(tl.float32), d[None, :], bias[None, :])
            dot = tl.fma(scale, center, dot)
            radius = tl.fma(tl.abs(scale), error[None, :], radius)
        center = tl.sum(dot, 1)
        upper = center + tl.sum(radius, 1) + 1.0e-5
        upper = tl.where(tl.abs(upper) < float("inf"), upper, float("inf"))
        upper = tl.inline_asm_elementwise(
            "cvt.rp.f16.f32 $0, $1;", "=h,f", [upper], dtype=tl.float16, is_pure=True, pack=1,
        )
        tl.store(screened_upper + row, upper, valid)
        better = valid & (center < float("inf")) & (center > best)
        best = tl.where(better, center, best)
        best_row = tl.where(better, row, best_row)
    _, winner = tl.reduce((best, best_row), 0, _argmax_pair)
    tl.store(block_best_row + pid, winner)



@tr.jit
def screen3_dp4a_m8(
    codes, stats, hi2, b5, scales, screened_upper, block_best_row,
    N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, TILE_N: tl.constexpr,
    QUAD_ONLY: tl.constexpr, WARPS: tl.constexpr = 4,
):
    """Reuse the top three weight planes across a quad or two quads of hidden rows."""
    # Process two adjacent subtiles at width eight to keep both quads in registers.
    ROWS: tl.constexpr = TILE_N if QUAD_ONLY else TILE_N // 2
    SUBTILES: tl.constexpr = TILE_N // ROWS
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    row_lane: tl.constexpr = gpu.SlicedEncoding(1, layout)
    rows = gpu.set_layout(tl.arange(0, ROWS), row_lane)
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))
    zero = gpu.set_layout(tl.zeros((ROWS, 32), tl.float32), layout)
    best = gpu.set_layout(tl.full((ROWS,), -float("inf"), tl.float32), row_lane)
    best_row = gpu.set_layout(tl.full((ROWS,), N, tl.int32), row_lane)
    best_dots = (best, best, best, best)
    best_rows = (best_row, best_row, best_row, best_row)
    if not QUAD_ONLY:
        best_dots += (best, best, best, best)
        best_rows += (best_row, best_row, best_row, best_row)
    pid = tl.program_id(0)
    for i in tl.range(pid * SUBTILES, tr.cdiv(N, ROWS), CTAS * SUBTILES, disable_licm=True):
        for sub in tl.range(SUBTILES, loop_unroll_factor=1):
            row = (i + sub) * ROWS + rows
            valid = row < N
            dot = (zero, zero, zero, zero)
            if not QUAD_ONLY:
                dot += (zero, zero, zero, zero)
            rad = dot
            for half in tl.static_range(K // 1024):
                block = half * 32 + lane
                off = row[:, None] * (K // 32) + block[None, :]
                pair = tl.load(hi2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0, cache_modifier=".cg")
                third = tl.load(b5 + off, valid[:, None], 0, cache_modifier=".cg")
                scale = tl.load(scales + off, valid[:, None], 0, cache_modifier=".cg").to(tl.float32)
                lo, hi = pair.to(tl.uint32), (pair >> 32).to(tl.uint32)
                dot, rad = _screen_half(codes, stats, lo, hi, third, None, scale, block, dot, rad, K, half, True)
            next_dots = ()
            next_rows = ()
            for t in tl.static_range(4 if QUAD_ONLY else 8):
                center = tl.sum(dot[t], 1)
                upper = center + tl.sum(rad[t], 1) + 1.0e-5
                upper = tl.where(tl.abs(upper) < float("inf"), upper, float("inf"))
                upper = tl.inline_asm_elementwise(
                    "cvt.rp.f16.f32 $0, $1;", "=h,f", [upper], dtype=tl.float16, is_pure=True, pack=1,
                )
                tl.store(screened_upper + t * N + row, upper, valid)
                better = valid & (center < float("inf")) & (center > best_dots[t])
                next_dots += (tl.where(better, center, best_dots[t]),)
                next_rows += (tl.where(better, row, best_rows[t]),)
            best_dots, best_rows = next_dots, next_rows
    for t in tl.static_range(4 if QUAD_ONLY else 8):
        _, winner = tl.reduce((best_dots[t], best_rows[t]), 0, _argmax_pair)
        tl.store(block_best_row + t * CTAS + pid, winner)
