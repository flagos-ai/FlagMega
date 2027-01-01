# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper dependent-launch pipeline for long BF16 projection rows."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _weight_tile(weight, row, columns, step, WIDTH: tl.constexpr, BLOCK: tl.constexpr, layout: tl.constexpr):
    pointers = tle.gpu.set_layout(weight + row * WIDTH + columns + step * BLOCK, layout)
    return tl.inline_asm_elementwise(
        "ld.global.L1::no_allocate.L2::128B.v4.b32 {$0,$1,$2,$3}, [$4];",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[pointers], dtype=tl.bfloat16, is_pure=False, pack=8,
    )


@triton.jit
def _activation(source, columns, step, BLOCK: tl.constexpr):
    return tl.load(source + columns + step * BLOCK, eviction_policy="evict_last").to(tl.float32)


@triton.jit
def _advance(source, weight, row, columns, step, acc0, acc1, current0, current1,
             WIDTH: tl.constexpr, BLOCK: tl.constexpr, layout: tl.constexpr):
    values = _activation(source, columns, step - 1, BLOCK)
    following0 = _weight_tile(weight, row, columns, step, WIDTH, BLOCK, layout)
    acc0 = tl.fma(values, current0.to(tl.float32), acc0)
    following1 = _weight_tile(weight, row + 1, columns, step, WIDTH, BLOCK, layout)
    acc1 = tl.fma(values, current1.to(tl.float32), acc1)
    return acc0, acc1, following0, following1


@triton.jit
def _residual_sum(acc, skip, RESIDUAL_FIRST: tl.constexpr):
    projection = tl.sum(acc, 0).to(tl.bfloat16).to(tl.float32)
    if RESIDUAL_FIRST:
        return (skip + projection).to(tl.bfloat16)
    return (projection + skip).to(tl.bfloat16)


@triton.jit
def dense_residual_pdl(source, weight, residual, result, stats, WIDTH: tl.constexpr, RESIDUAL_FIRST: tl.constexpr):
    BLOCK: tl.constexpr = 1024
    STEPS: tl.constexpr = WIDTH // BLOCK
    layout: tl.constexpr = tle.gpu.BlockEncoding([8], [32], [4], [0])
    columns = tle.gpu.set_layout(tl.arange(0, BLOCK), layout)
    row = tl.program_id(0) * 2

    first0 = _weight_tile(weight, row, columns, 0, WIDTH, BLOCK, layout)
    first1 = _weight_tile(weight, row + 1, columns, 0, WIDTH, BLOCK, layout)
    second0 = _weight_tile(weight, row, columns, 1, WIDTH, BLOCK, layout)
    second1 = _weight_tile(weight, row + 1, columns, 1, WIDTH, BLOCK, layout)
    current0 = _weight_tile(weight, row, columns, 2, WIDTH, BLOCK, layout)
    current1 = _weight_tile(weight, row + 1, columns, 2, WIDTH, BLOCK, layout)
    tl.inline_asm_elementwise("griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1)

    skip0 = tl.load(residual + row, eviction_policy="evict_last").to(tl.float32)
    skip1 = tl.load(residual + row + 1, eviction_policy="evict_last").to(tl.float32)
    values = _activation(source, columns, 0, BLOCK)
    zero = tle.gpu.set_layout(tl.full((BLOCK,), 0.0, tl.float32), layout)
    acc0 = tl.fma(values, first0.to(tl.float32), zero)
    acc1 = tl.fma(values, first1.to(tl.float32), zero)
    values = _activation(source, columns, 1, BLOCK)
    acc0 = tl.fma(values, second0.to(tl.float32), acc0)
    acc1 = tl.fma(values, second1.to(tl.float32), acc1)
    for step in tl.range(3, STEPS // 2, loop_unroll_factor=2):
        acc0, acc1, current0, current1 = _advance(
            source, weight, row, columns, step, acc0, acc1, current0, current1, WIDTH, BLOCK, layout,
        )

    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )
    for step in tl.range(STEPS // 2, STEPS, loop_unroll_factor=2):
        acc0, acc1, current0, current1 = _advance(
            source, weight, row, columns, step, acc0, acc1, current0, current1, WIDTH, BLOCK, layout,
        )
    values = _activation(source, columns, STEPS - 1, BLOCK)
    acc0 = tl.fma(values, current0.to(tl.float32), acc0)
    acc1 = tl.fma(values, current1.to(tl.float32), acc1)
    out0 = _residual_sum(acc0, skip0, RESIDUAL_FIRST)
    out1 = _residual_sum(acc1, skip1, RESIDUAL_FIRST)
    tl.store(result + row, out0, eviction_policy="evict_last")
    tl.store(result + row + 1, out1, eviction_policy="evict_last")
    if stats is not None:
        square0 = out0.to(tl.float32) * out0.to(tl.float32)
        square1 = out1.to(tl.float32) * out1.to(tl.float32)
        tl.store(stats + tl.program_id(0), square0 + square1)
