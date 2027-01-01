# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper PDL persistent RMSNorm + LM-head + FP32 logits + argmax kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _load_weight_ef128b(ptr, rows, cols, width: tl.constexpr, layout: tl.constexpr):
    ptrs = tle.gpu.set_layout(ptr + rows * width + cols, layout)
    return tl.inline_asm_elementwise(
        "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        "ld.global.L1::no_allocate.L2::128B.L2::cache_hint.v4.b32 {$0,$1,$2,$3}, [$4], pol; }",
        constraints="=r,=r,=r,=r,l,l,l,l,l,l,l,l",
        args=[ptrs],
        dtype=tl.bfloat16,
        is_pure=False,
        pack=8,
    )


@triton.jit
def _argmax_pair(left_value, left_index, right_value, right_index):
    right = (right_value > left_value) | ((right_value == left_value) & (right_index < left_index))
    return tl.where(right, right_value, left_value), tl.where(right, right_index, left_index)


@triton.jit
def _vocab_merge_argmax(
    partials_ptr, next_token_ptr, N: tl.constexpr, P: tl.constexpr, WARPS: tl.constexpr,
    PDL: tl.constexpr, USE_SUM_SQ: tl.constexpr,
):
    tl.debug_barrier()
    merge_layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
    offsets = tle.gpu.set_layout(tl.arange(0, triton.next_power_of_2(P)), merge_layout)
    partials_f32 = partials_ptr.to(tl.pointer_type(tl.float32))
    row_values = tl.load(partials_f32 + offsets, offsets < P, -float("inf"), cache_modifier=".cg")
    row_indices = tl.load(partials_ptr + P + offsets, offsets < P, N, cache_modifier=".cg")
    _, winner = tl.reduce((row_values, row_indices), 0, _argmax_pair)
    tl.store(next_token_ptr, winner.to(tl.int32))
    tl.store(partials_ptr + 2 * P, 0)
    tl.store(partials_ptr + 2 * P + 1, 0)
    if USE_SUM_SQ:
        tl.store(partials_f32 + 2 * P + 2 + tl.arange(0, 32), 0.0)
    if PDL:
        tl.inline_asm_elementwise(
            "griddepcontrol.launch_dependents; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
        )


@triton.jit
def dense_vocab_pdl(
    x_ptr,
    norm_weight_ptr,
    weight_ptr,
    logits_ptr,
    next_token_ptr,
    partials_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    TN: tl.constexpr,
    BK: tl.constexpr,
    WARPS: tl.constexpr,
    PREFETCH: tl.constexpr,
    P: tl.constexpr,
    EPS: tl.constexpr,
    BIAS: tl.constexpr,
    ROUND_BF16: tl.constexpr,
    PDL: tl.constexpr,
    USE_SUM_SQ: tl.constexpr = False,
):
    STEPS: tl.constexpr = K // BK
    TILES: tl.constexpr = N // TN
    STATIC_TILES: tl.constexpr = min(TILES, max(1, TILES // P - 1) * P)
    NORM_TILE: tl.constexpr = triton.next_power_of_2(K)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [WARPS, 1], [1, 0])
    x_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, layout)
    n_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, layout)
    lane_n = tle.gpu.set_layout(tl.arange(0, TN), n_layout)
    lane_k = tle.gpu.set_layout(tl.arange(0, BK), x_layout)
    cols = tle.gpu.set_layout(lane_k[None, :], layout)
    pid = tl.program_id(0)
    rows = pid * TN + lane_n
    rows_2d = tle.gpu.set_layout(rows[:, None], layout)

    norm_layout: tl.constexpr = tle.gpu.BlockEncoding([8], [32], [WARPS], [0])
    norm_cols = tle.gpu.set_layout(tl.arange(0, NORM_TILE), norm_layout)
    scale = tl.load(norm_weight_ptr + norm_cols, norm_cols < K, 0, eviction_policy="evict_last")

    current = _load_weight_ef128b(weight_ptr, rows_2d, cols, K, layout)
    if PREFETCH >= 2 and STEPS > 1:
        second = _load_weight_ef128b(weight_ptr, rows_2d, cols + BK, K, layout)
    if PREFETCH >= 3 and STEPS > 2:
        third = _load_weight_ef128b(weight_ptr, rows_2d, cols + 2 * BK, K, layout)

    if PDL:
        tl.inline_asm_elementwise(
            "griddepcontrol.wait; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1,
        )

    values = tl.load(x_ptr + norm_cols, norm_cols < K, 0, eviction_policy="evict_last").to(tl.float32)
    partials_f32 = partials_ptr.to(tl.pointer_type(tl.float32))
    if USE_SUM_SQ:
        sum_layout: tl.constexpr = tle.gpu.BlockEncoding([1], [32], [WARPS], [0])
        shards = tle.gpu.set_layout(tl.arange(0, 32), sum_layout)
        sum_sq = tl.load(partials_f32 + 2 * P + 2 + shards, eviction_policy="evict_last")
        inverse = tl.rsqrt(tl.sum(sum_sq, 0) * (1.0 / K) + EPS)
    else:
        warp_cols = tle.gpu.set_layout(tl.arange(0, 256), norm_layout)
        squares = tle.gpu.set_layout(tl.zeros((256,), tl.float32), norm_layout)
        for norm_step in tl.static_range(K // 256):
            chunk_x = tl.load(x_ptr + warp_cols + norm_step * 256, eviction_policy="evict_last").to(tl.float32)
            squares = tl.fma(chunk_x, chunk_x, squares)
        inverse = tl.rsqrt(tl.sum(squares, 0) * (1.0 / K) + EPS)
    rounded = (values * inverse).to(tl.bfloat16).to(tl.float32)
    scale_f32 = scale.to(tl.float32) if BIAS == 0.0 else (scale.to(tl.float32) + BIAS).to(tl.bfloat16).to(tl.float32)
    normalized = (rounded * scale_f32).to(tl.bfloat16)
    scratch = tle.gpu.alloc((NORM_TILE,), tl.bfloat16, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(scratch, (0,))
    tl.store(shared + norm_cols, normalized)
    tl.debug_barrier()

    best = tle.gpu.set_layout(tl.full((TN,), -float("inf"), tl.float32), n_layout)
    indices = tle.gpu.set_layout(tl.full((TN,), N, tl.int32), n_layout)

    tile = pid
    while tile < TILES:
        rows = tile * TN + lane_n
        rows_2d = tle.gpu.set_layout(rows[:, None], layout)
        next_tile = tile + P
        if STATIC_TILES < TILES and next_tile >= STATIC_TILES:
            next_tile = STATIC_TILES + tl.atomic_add(partials_ptr + 2 * P, 1, sem="relaxed", scope="gpu")

        acc = tle.gpu.set_layout(tl.zeros((TN, BK), tl.float32), layout)
        first_step: tl.constexpr = min(PREFETCH, STEPS)
        if first_step >= 2:
            norm_tile = tl.load(shared + lane_k)
            acc = tl.fma(tle.gpu.set_layout(norm_tile[None, :], layout).to(tl.float32), current.to(tl.float32), acc)
            current = second
        if first_step >= 3:
            norm_tile = tl.load(shared + lane_k + BK)
            acc = tl.fma(tle.gpu.set_layout(norm_tile[None, :], layout).to(tl.float32), current.to(tl.float32), acc)
            current = third
        for step in tl.range(first_step, STEPS, loop_unroll_factor=2):
            norm_tile = tl.load(shared + lane_k + (step - 1) * BK)
            following = _load_weight_ef128b(weight_ptr, rows_2d, cols + step * BK, K, layout)
            acc = tl.fma(tle.gpu.set_layout(norm_tile[None, :], layout).to(tl.float32), current.to(tl.float32), acc)
            current = following

        norm_tile = tl.load(shared + lane_k + (STEPS - 1) * BK)
        acc = tl.fma(tle.gpu.set_layout(norm_tile[None, :], layout).to(tl.float32), current.to(tl.float32), acc)

        next_rows = tle.gpu.set_layout((next_tile * TN + lane_n)[:, None], layout)
        if next_tile < TILES:
            current = _load_weight_ef128b(weight_ptr, next_rows, cols, K, layout)
        logits = tl.sum(acc, 1)
        if next_tile < TILES and PREFETCH >= 2 and STEPS > 1:
            second = _load_weight_ef128b(weight_ptr, next_rows, cols + BK, K, layout)
        if next_tile < TILES and PREFETCH >= 3 and STEPS > 2:
            third = _load_weight_ef128b(weight_ptr, next_rows, cols + 2 * BK, K, layout)
        if ROUND_BF16:
            logits = logits.to(tl.bfloat16).to(tl.float32)
        tl.store(logits_ptr + rows, logits, eviction_policy="evict_first")
        best, indices = _argmax_pair(best, indices, logits, rows)
        tile = next_tile

    maximum, index = tl.reduce((best, indices), 0, _argmax_pair)
    tl.store(partials_f32 + pid, maximum, eviction_policy="evict_last")
    tl.store(partials_ptr + P + pid, index, eviction_policy="evict_last")
    tl.debug_barrier()
    tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, 0;", "=r,~{memory}", [], tl.int32, False, 1)
    arrived = tl.atomic_add(partials_ptr + 2 * P + 1, 1, sem="acq_rel", scope="gpu")
    if arrived == P - 1:
        _vocab_merge_argmax(partials_ptr, next_token_ptr, N, P, WARPS, PDL, USE_SUM_SQ)
