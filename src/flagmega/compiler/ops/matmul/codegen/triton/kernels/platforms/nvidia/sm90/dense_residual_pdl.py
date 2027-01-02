# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Register-pipelined long-K BF16 residual GEMV with Hopper dependent launch."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_weight_1d(pointer, row, cols, width: tl.constexpr, layout: tl.constexpr):
    lanes = tle.gpu.set_layout(pointer + row * width + cols, layout)
    return tl.inline_asm_elementwise(
        "ld.global.L1::no_allocate.L2::128B.v4.b32 {$0,$1,$2,$3}, [$4];",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[lanes],
        dtype=tl.bfloat16,
        is_pure=False,
        pack=8,
    )


@triton.jit
def dense_residual_pdl_down(
    source,
    weight,
    residual,
    result,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    TILE_K: tl.constexpr,
    WARPS: tl.constexpr,
    PREFETCH: tl.constexpr,
    RESIDUAL_FIRST: tl.constexpr,
    sum_sq_out=None,
):
    STEPS: tl.constexpr = WIDTH // TILE_K
    DEPTH: tl.constexpr = min(PREFETCH, STEPS)
    layout_1d: tl.constexpr = tle.gpu.BlockEncoding([8], [32], [WARPS], [0])
    cols = tle.gpu.set_layout(tl.arange(0, TILE_K), layout_1d)
    first_row = tl.program_id(0) * ROWS

    prefetched = ()
    for stage in tl.static_range(DEPTH):
        stage_rows = ()
        for row in tl.static_range(ROWS):
            stage_rows += (_load_weight_1d(weight, first_row + row, cols + stage * TILE_K, WIDTH, layout_1d),)
        prefetched += (stage_rows,)

    tl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )

    skips = ()
    for row in tl.static_range(ROWS):
        skips += (tl.load(residual + first_row + row, eviction_policy="evict_last"),)

    accumulators = ()
    for _ in tl.static_range(ROWS):
        accumulators += (tle.gpu.set_layout(tl.zeros((TILE_K,), tl.float32), layout_1d),)

    for stage in tl.static_range(DEPTH - 1):
        activation = tl.load(source + cols + stage * TILE_K, eviction_policy="evict_last").to(tl.float32)
        updated = ()
        for row in tl.static_range(ROWS):
            updated += (tl.fma(activation, prefetched[stage][row].to(tl.float32), accumulators[row]),)
        accumulators = updated

    current = prefetched[DEPTH - 1]
    mid_step: tl.constexpr = max(DEPTH, STEPS // 2)
    for step in tl.range(DEPTH, mid_step, loop_unroll_factor=2):
        activation = tl.load(source + cols + (step - 1) * TILE_K, eviction_policy="evict_last").to(tl.float32)
        following = ()
        updated = ()
        for row in tl.static_range(ROWS):
            following += (_load_weight_1d(weight, first_row + row, cols + step * TILE_K, WIDTH, layout_1d),)
            updated += (tl.fma(activation, current[row].to(tl.float32), accumulators[row]),)
        accumulators = updated
        current = following

    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )

    for step in tl.range(mid_step, STEPS, loop_unroll_factor=2):
        activation = tl.load(source + cols + (step - 1) * TILE_K, eviction_policy="evict_last").to(tl.float32)
        following = ()
        updated = ()
        for row in tl.static_range(ROWS):
            following += (_load_weight_1d(weight, first_row + row, cols + step * TILE_K, WIDTH, layout_1d),)
            updated += (tl.fma(activation, current[row].to(tl.float32), accumulators[row]),)
        accumulators = updated
        current = following

    activation = tl.load(source + cols + (STEPS - 1) * TILE_K, eviction_policy="evict_last").to(tl.float32)
    updated = ()
    for row in tl.static_range(ROWS):
        updated += (tl.fma(activation, current[row].to(tl.float32), accumulators[row]),)

    if sum_sq_out is not None:
        sum_sq = tl.full((), 0.0, tl.float32)
    for row in tl.static_range(ROWS):
        index = first_row + row
        projection = tl.sum(updated[row], 0).to(tl.bfloat16).to(tl.float32)
        skip = skips[row].to(tl.float32)
        out_bf16 = (skip + projection if RESIDUAL_FIRST else projection + skip).to(tl.bfloat16)
        tl.store(result + index, out_bf16, eviction_policy="evict_last")
        if sum_sq_out is not None:
            rounded = out_bf16.to(tl.float32)
            sum_sq += rounded * rounded
    if sum_sq_out is not None:
        tl.atomic_add(sum_sq_out + (tl.program_id(0) & 31), sum_sq, sem="relaxed")


@triton.jit
def _load_weight_2d(pointer, rows, cols, width: tl.constexpr, layout: tl.constexpr):
    lanes = tle.gpu.set_layout(pointer + rows * width + cols, layout)
    return tl.inline_asm_elementwise(
        "ld.global.L1::no_allocate.L2::128B.v4.b32 {$0,$1,$2,$3}, [$4];",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[lanes],
        dtype=tl.bfloat16,
        is_pure=False,
        pack=8,
    )


@triton.jit
def dense_residual_pdl_o(
    source,
    weight,
    residual,
    result,
    stats_out,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    TILE_K: tl.constexpr,
    WARPS: tl.constexpr,
    STATS_GROUPS: tl.constexpr,
    STATS_TILE: tl.constexpr,
    RESIDUAL_FIRST: tl.constexpr,
    clear_sum_sq=None,
):
    STEPS: tl.constexpr = WIDTH // TILE_K
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [WARPS, 1], [1, 0])
    x_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    n_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    lane_n = tle.gpu.set_layout(tl.arange(0, ROWS), n_layout)
    lane_k = tle.gpu.set_layout(tl.arange(0, TILE_K), x_layout)
    cols = tle.gpu.set_layout(lane_k[None, :], layout)
    rows = tl.program_id(0) * ROWS + lane_n
    rows_2d = tle.gpu.set_layout(rows[:, None], layout)

    weights = ()
    for step in tl.static_range(STEPS):
        weights += (_load_weight_2d(weight, rows_2d, cols + step * TILE_K, WIDTH, layout),)

    tl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )
    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
    )
    skip = tl.load(residual + rows, eviction_policy="evict_last")

    acc = tle.gpu.set_layout(tl.zeros((ROWS, TILE_K), tl.float32), layout)
    for step in tl.static_range(STEPS):
        value = tl.load(source + lane_k + step * TILE_K, eviction_policy="evict_last").to(tl.float32)
        acc = tl.fma(tle.gpu.set_layout(value[None, :], layout), weights[step].to(tl.float32), acc)

    projection = tl.sum(acc, 1).to(tl.bfloat16).to(tl.float32)
    out = (skip.to(tl.float32) + projection if RESIDUAL_FIRST else projection + skip.to(tl.float32)).to(tl.bfloat16)
    tl.store(result + rows, out, eviction_policy="evict_last")
    rounded = out.to(tl.float32)
    sq = rounded * rounded
    if clear_sum_sq is not None and tl.program_id(0) == 0:
        tl.store(clear_sum_sq + tl.arange(0, 32), 0.0)
    if STATS_GROUPS == 1:
        tl.store(stats_out + tl.program_id(0), tl.sum(sq, 0), eviction_policy="evict_last")
    else:
        groups = tl.reshape(sq, (STATS_GROUPS, STATS_TILE))
        stats_slot = tl.program_id(0) * STATS_GROUPS + tl.arange(0, STATS_GROUPS)
        tl.store(stats_out + stats_slot, tl.sum(groups, 1), eviction_policy="evict_last")
