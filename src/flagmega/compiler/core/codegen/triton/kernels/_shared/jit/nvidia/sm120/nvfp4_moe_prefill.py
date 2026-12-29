# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 native W4A4 FP4 Tensor Core grouped MoE kernels for prefill."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _route_max(left, right):
    return tl.maximum(left, right)


@triton.jit
def count_routes(
    Ids, Counts, T,
    TOP_K: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
):
    """Per-block expert route histogram for counting-sort permutation."""
    total_pairs = T * TOP_K
    active_blocks = tl.cdiv(total_pairs, BLOCK)
    e = tl.arange(0, EXPERTS)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in tl.range(base_tid, active_blocks, stride):
        i = block * BLOCK + tl.arange(0, BLOCK)
        active = i < total_pairs
        expert = tl.load(Ids + i, active, 0)
        counts = tl.histogram(expert, EXPERTS, mask=active)
        tl.store(Counts + e * MAX_BLOCKS + block, counts)


@triton.jit
def prefix_routes(
    Counts, Offsets, BlockOffsets, T,
    TOP_K: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
):
    """Single-CTA prefix sum over per-block expert counts."""
    experts = tl.arange(0, EXPERTS)
    active_blocks = tl.cdiv(T * TOP_K, BLOCK)
    b_tile: tl.constexpr = 32
    b_off = tl.arange(0, b_tile)
    totals = tl.zeros((EXPERTS,), tl.int32)
    for b_start in tl.range(0, active_blocks, b_tile):
        blocks = b_start + b_off
        valid = blocks[None, :] < active_blocks
        c = tl.load(Counts + experts[:, None] * MAX_BLOCKS + blocks[None, :], valid, 0)
        totals += tl.sum(c, 1)
    ends = tl.cumsum(totals)
    starts = ends - totals
    total_routes = tl.sum(totals, 0)
    tl.store(Offsets + experts, starts)
    tl.store(Offsets + EXPERTS, total_routes)
    running = starts
    for b_start in tl.range(0, active_blocks, b_tile):
        blocks = b_start + b_off
        valid = blocks[None, :] < active_blocks
        pos = experts[:, None] * MAX_BLOCKS + blocks[None, :]
        c = tl.load(Counts + pos, valid, 0)
        tl.store(BlockOffsets + pos, running[:, None] + tl.cumsum(c, 1) - c, valid)
        running += tl.sum(c, 1)


@triton.jit
def scatter_routes(
    Ids, BlockOffsets, SortedTokens, SortedRoutes, T,
    TOP_K: tl.constexpr, BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
):
    """Scatter (token, route) pairs into expert-contiguous sorted order."""
    total_pairs = T * TOP_K
    active_blocks = tl.cdiv(total_pairs, BLOCK)
    lane = tl.arange(0, BLOCK)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in tl.range(base_tid, active_blocks, stride):
        base = block * BLOCK
        pos = base + lane
        in_range = pos < total_pairs
        expert = tl.load(Ids + pos, in_range, 0).to(tl.uint32)
        key = tl.sort(expert * BLOCK + lane.to(tl.uint32), descending=False)
        s_expert = key // BLOCK
        prev = tl.gather(s_expert, tl.maximum(lane - 1, 0), axis=0)
        begin = tl.associative_scan(tl.where(s_expert != prev, lane, 0), 0, _route_max)
        pair = base + (key % BLOCK).to(tl.int32)
        valid = pair < total_pairs
        cell = s_expert.to(tl.int32) * MAX_BLOCKS + block
        dst = tl.load(BlockOffsets + cell, valid, 0) + (lane - begin)
        tl.store(SortedTokens + dst, pair // TOP_K, valid)
        tl.store(SortedRoutes + dst, pair % TOP_K, valid)


@triton.jit
def quantize_activation_tile(
    x, Codes, Scales, Globals, row, active,
    WIDTH: tl.constexpr, ROWS: tl.constexpr,
):
    """Quantize a [ROWS, WIDTH] FP32 activation tile to block-16 NVFP4 (e2m1x2 + e4m3)."""
    global_scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 1), 2688.0), 1e-12)
    tl.store(Globals + row, global_scale, active)
    maximum = tl.max(tl.reshape(tl.abs(x), (ROWS, WIDTH // 16, 16)), 2)
    scale = tl.div_rn(maximum, 6.0 * global_scale[:, None]).to(tl.float8e4nv)
    denom = scale.to(tl.float32) * global_scale[:, None]
    inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
    pairs = (x.reshape(ROWS, WIDTH // 16, 16) * inv[:, :, None]).reshape(ROWS, WIDTH // 2, 2)
    lo, hi = tl.split(pairs)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
        "=r,f,f",
        [lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(
        Codes + row[:, None].to(tl.int64) * (WIDTH // 2) + tl.arange(0, WIDTH // 2)[None, :],
        packed,
        active[:, None],
    )
    tl.store(
        Scales + row[:, None].to(tl.int64) * (WIDTH // 16) + tl.arange(0, WIDTH // 16)[None, :],
        scale.to(tl.uint8, bitcast=True),
        active[:, None],
    )


@triton.jit
def quantize_rows_fp4(
    X, Codes, Scales, Globals, rows, x_stride,
    WIDTH: tl.constexpr, ROWS: tl.constexpr = 4,
):
    """Quantize [rows, WIDTH] input activations into NVFP4 codes, scales, and per-row globals."""
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    total_tiles = tl.cdiv(rows, ROWS)
    col = tl.arange(0, WIDTH)
    r_idx = tl.arange(0, ROWS)
    for tile in tl.range(base_tid, total_tiles, stride):
        row = tile * ROWS + r_idx
        active = row < rows
        x = tl.load(X + row[:, None].to(tl.int64) * x_stride + col[None, :], active[:, None], 0.0).to(tl.float32)
        quantize_activation_tile(x, Codes, Scales, Globals, row, active, WIDTH, ROWS)


@triton.jit
def _resolve_expert_bank(
    Slots, Resident, Stage, Cold, SortedTokens, SortedRoutes, start,
    TOP_K: tl.constexpr, SLOT_BYTES: tl.constexpr,
):
    tok0 = tl.load(SortedTokens + start)
    route0 = tl.load(SortedRoutes + start)
    pair0 = tok0 * TOP_K + route0
    slot_off = tl.load(Slots + pair0)
    is_cold = slot_off < 0
    cold_ptr = tl.where(tok0 == 0, Stage + route0.to(tl.int64) * SLOT_BYTES, Cold + (~slot_off))
    return tl.where(is_cold, cold_ptr, Resident + slot_off)


@triton.jit
def _weight_tile(Bank, n, kk, gg, valid_n, N: tl.constexpr, K: tl.constexpr, EVICTION: tl.constexpr = None):
    packed = tl.load(
        Bank + n[:, None].to(tl.int64) * (K // 2) + kk[None, :],
        valid_n[:, None],
        0,
        eviction_policy=EVICTION,
    )
    scales = tl.load(
        Bank + N * (K // 2) + n[:, None].to(tl.int64) * (K // 16) + gg[None, :],
        valid_n[:, None],
        0,
        eviction_policy=EVICTION,
    )
    return tl.trans(packed), scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def grouped_gate_up_swiglu_bf16(
    Resident, Stage, Cold, Slots, Offsets, SortedTokens, SortedRoutes,
    ACodes, AScales, AGlobals, ActOut,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr, SLOT_BYTES: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    WARPS_M: tl.constexpr = 2, WARPS_N: tl.constexpr = 2,
):
    """Fused W4A4 FP4 gate+up+SwiGLU writing BF16 sorted activations [T*TOP_K, N]."""
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    col = tl.arange(0, 2 * BN)
    out_n_off = tl.arange(0, BN)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    for task in tl.range(base_tid, EXPERTS * tiles_n, stride):
        expert = task // tiles_n
        pn = task % tiles_n
        start = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        if start < end:
            bank = _resolve_expert_bank(
                Slots, Resident, Stage, Cold, SortedTokens, SortedRoutes, start, TOP_K, SLOT_BYTES,
            )
            w_gate = bank + GATE_OFF
            w_up = bank + UP_OFF
            gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            n = pn * BN + col % BN
            pair_bank = tl.where(col < BN, w_gate, w_up)
            valid_pair_n = n < N
            out_n = pn * BN + out_n_off
            valid_out_n = out_n < N
            for begin in tl.range(start, end, BM):
                m = begin + tl.arange(0, BM)
                m_ok = m < end
                source = tl.load(SortedTokens + m, m_ok, 0)
                acc = tl.zeros((BM, 2 * BN), tl.float32)
                for k_step in tl.range(0, K // BK, num_stages=STAGES):
                    kk = k_step * (BK // 2) + tl.arange(0, BK // 2)
                    gg = k_step * (BK // 16) + tl.arange(0, BK // 16)
                    packed, wscales = _weight_tile(pair_bank[:, None], n, kk, gg, valid_pair_n, N, K, "evict_first")
                    a = tl.load(ACodes + source[:, None].to(tl.int64) * (K // 2) + kk[None, :], m_ok[:, None], 0)
                    sa = tl.load(AScales + source[:, None].to(tl.int64) * (K // 16) + gg[None, :], m_ok[:, None], 0)
                    acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", packed, wscales, "e2m1", acc)
                gate_res, up_res = tl.split(acc.reshape(BM, 2, BN).permute(0, 2, 1))
                amax = tl.load(AGlobals + source, m_ok, 0.0)
                gate_res *= amax[:, None] * gs_gate
                up_res *= amax[:, None] * gs_up
                act = (gate_res * tl.sigmoid(gate_res)) * up_res
                dst = tle.gpu.set_layout(ActOut + m[:, None].to(tl.int64) * N + out_n[None, :], layout)
                tl.store(dst, act.to(tl.bfloat16), m_ok[:, None] & valid_out_n[None, :])


@triton.jit
def grouped_down_fp4(
    Resident, Stage, Cold, Slots, Offsets, SortedTokens, SortedRoutes,
    ActCodes, ActScales, ActGlobals, PartsOut,
    DOWN_OFF: tl.constexpr, SLOT_BYTES: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    WARPS_M: tl.constexpr = 2, WARPS_N: tl.constexpr = 2,
):
    """W4A4 FP4 grouped down projection keeping K=512 weights resident in registers across tokens."""
    tl.static_assert(K == 512)
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    kk0 = tl.arange(0, 128)
    gg0 = tl.arange(0, 16)
    kk1 = 128 + tl.arange(0, 128)
    gg1 = 16 + tl.arange(0, 16)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    for task in tl.range(base_tid, EXPERTS * tiles_n, stride):
        expert = task // tiles_n
        pn = task % tiles_n
        start = tl.load(Offsets + expert)
        end = tl.load(Offsets + expert + 1)
        if start < end:
            bank = _resolve_expert_bank(
                Slots, Resident, Stage, Cold, SortedTokens, SortedRoutes, start, TOP_K, SLOT_BYTES,
            )
            w_down = bank + DOWN_OFF
            wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            n = pn * BN + tl.arange(0, BN)
            valid_n = n < N
            w0, sw0 = _weight_tile(w_down, n, kk0, gg0, valid_n, N, K)
            w1, sw1 = _weight_tile(w_down, n, kk1, gg1, valid_n, N, K)
            for begin in tl.range(start, end, BM):
                m = begin + tl.arange(0, BM)
                m_ok = m < end
                a0 = tl.load(ActCodes + m[:, None].to(tl.int64) * (K // 2) + kk0[None, :], m_ok[:, None], 0)
                sa0 = tl.load(ActScales + m[:, None].to(tl.int64) * (K // 16) + gg0[None, :], m_ok[:, None], 0).to(
                    tl.float8e4nv, bitcast=True
                )
                acc = tl.dot_scaled(a0, sa0, "e2m1", w0, sw0, "e2m1", tl.zeros((BM, BN), tl.float32))
                a1 = tl.load(ActCodes + m[:, None].to(tl.int64) * (K // 2) + kk1[None, :], m_ok[:, None], 0)
                sa1 = tl.load(ActScales + m[:, None].to(tl.int64) * (K // 16) + gg1[None, :], m_ok[:, None], 0).to(
                    tl.float8e4nv, bitcast=True
                )
                acc = tl.dot_scaled(a1, sa1, "e2m1", w1, sw1, "e2m1", acc)
                amax = tl.load(ActGlobals + m, m_ok, 0.0)
                result = acc * (amax[:, None] * wscale)
                tok = tl.load(SortedTokens + m, m_ok, 0)
                route = tl.load(SortedRoutes + m, m_ok, 0)
                dest = tok * TOP_K + route
                out_ptr = tle.gpu.set_layout(PartsOut + dest[:, None].to(tl.int64) * N + n[None, :], layout)
                tl.store(out_ptr, result.to(tl.bfloat16), m_ok[:, None] & valid_n[None, :])


@triton.jit
def combine_routes_fp32(
    Parts, Scores, Output, tokens, out_stride,
    TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, OUT_DTYPE: tl.constexpr,
):
    """Weighted reduction over TOP_K expert outputs in fixed route order (batch-invariant)."""
    tiles_n: tl.constexpr = triton.cdiv(WIDTH, BLOCK)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    for task in tl.range(base_tid, tokens * tiles_n, stride):
        tok = task // tiles_n
        pn = task % tiles_n
        col = pn * BLOCK + lane
        valid = col < WIDTH
        acc = tl.zeros((BLOCK,), tl.float32)
        for route in tl.static_range(TOP_K):
            pair = tok * TOP_K + route
            val = tl.load(Parts + pair.to(tl.int64) * WIDTH + col, valid, 0.0).to(tl.float32)
            score = tl.load(Scores + pair).to(tl.float32)
            acc += val * score
        tl.store(Output + tok.to(tl.int64) * out_stride + col, acc.to(OUT_DTYPE), valid)


@triton.jit
def dispatch_prefill_moe_phase(
    X, Ids, Scores, Stage, Slots, Resident, Cold, Output,
    Counts, BlockOffs, Offsets, SortedTok, SortedRoute,
    ACodes, AScales, AGlobals, ActBf16, ActCodes, ActScales, ActGlobals, Parts,
    tokens, x_stride, out_stride,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr, DOWN_OFF: tl.constexpr, SLOT_BYTES: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, INTER: tl.constexpr, K: tl.constexpr,
    MAX_BLOCKS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr, PHASE: tl.constexpr,
):
    """Unified multi-phase dispatcher for SM120 prefill W4A4 FP4 routed MoE."""
    if PHASE == 0:
        count_routes(Ids, Counts, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS)
    elif PHASE == 1:
        prefix_routes(Counts, Offsets, BlockOffs, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS)
    elif PHASE == 2:
        scatter_routes(Ids, BlockOffs, SortedTok, SortedRoute, tokens, TOP_K, 512, MAX_BLOCKS)
    elif PHASE == 3:
        quantize_rows_fp4(X, ACodes, AScales, AGlobals, tokens, x_stride, K, 4)
    elif PHASE == 4:
        grouped_gate_up_swiglu_bf16(
            Resident, Stage, Cold, Slots, Offsets, SortedTok, SortedRoute,
            ACodes, AScales, AGlobals, ActBf16,
            GATE_OFF, UP_OFF, SLOT_BYTES, EXPERTS, TOP_K, INTER, K, BM, BN, BK, STAGES, 2, 2,
        )
    elif PHASE == 5:
        quantize_rows_fp4(ActBf16, ActCodes, ActScales, ActGlobals, tokens * TOP_K, INTER, INTER, 4)
    elif PHASE == 6:
        grouped_down_fp4(
            Resident, Stage, Cold, Slots, Offsets, SortedTok, SortedRoute,
            ActCodes, ActScales, ActGlobals, Parts,
            DOWN_OFF, SLOT_BYTES, EXPERTS, TOP_K, K, INTER, BM, 128, 2, 2,
        )
    else:
        combine_routes_fp32(Parts, Scores, Output, tokens, out_stride, TOP_K, K, 256, OUT_DTYPE)
