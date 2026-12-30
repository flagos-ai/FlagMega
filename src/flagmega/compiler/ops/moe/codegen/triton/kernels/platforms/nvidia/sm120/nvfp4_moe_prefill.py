# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 native W4A4 FP4 Tensor Core grouped MoE kernels for prefill with async cold staging."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl


@triton.jit
def _route_max(left, right):
    return tl.maximum(left, right)


@triton.jit
def count_routes(
    Ids, Slots, Counts, ExpertSlots, T,
    TOP_K: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
):
    """Per-block expert route histogram and per-expert residency/cold slot map."""
    total_pairs = T * TOP_K
    active_blocks = tl.cdiv(total_pairs, BLOCK)
    e = tl.arange(0, EXPERTS)
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    for block in tl.range(base_tid, active_blocks, stride):
        i = block * BLOCK + tl.arange(0, BLOCK)
        active = i < total_pairs
        expert = tl.load(Ids + i, active, 0)
        slot_off = tl.load(Slots + i, active, 0)
        tl.store(ExpertSlots + expert, slot_off, active)
        counts = tl.histogram(expert, EXPERTS, mask=active)
        tl.store(Counts + e * MAX_BLOCKS + block, counts)


@triton.jit
def prefix_routes(
    Counts, Offsets, BlockOffsets, ExpertSlots, T,
    TOP_K: tl.constexpr, EXPERTS: tl.constexpr, BLOCK: tl.constexpr, MAX_BLOCKS: tl.constexpr,
    Snapshot=None, STAGE_MODE: tl.constexpr = 0, TASK_BM: tl.constexpr = 0,
):
    """Single-CTA prefix sum over per-block expert counts with optional cold-stage snapshot."""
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
    is_res = tl.load(ExpertSlots + experts) >= 0
    if STAGE_MODE == 1:
        is_cold = (totals > 0) & (~is_res)
        tl.store(Snapshot + experts, tl.where(is_cold, ~starts, starts))
        tl.store(Snapshot + EXPERTS, total_routes)
    running = starts
    for b_start in tl.range(0, active_blocks, b_tile):
        blocks = b_start + b_off
        valid = blocks[None, :] < active_blocks
        pos = experts[:, None] * MAX_BLOCKS + blocks[None, :]
        c = tl.load(Counts + pos, valid, 0)
        tl.store(BlockOffsets + pos, running[:, None] + tl.cumsum(c, 1) - c, valid)
        running += tl.sum(c, 1)
    if STAGE_MODE == 1 and TASK_BM > 0:
        # Counts is dead after BlockOffsets; recycle it for resident TaskOffsets and compact ActiveExperts.
        tl.static_assert(EXPERTS * MAX_BLOCKS >= 2 * EXPERTS + 2)
        tl.debug_barrier()
        res_rows = tl.where(is_res, totals, 0)
        t_counts = tl.cdiv(res_rows, TASK_BM)
        t_ends = tl.cumsum(t_counts)
        tl.store(Counts + experts, t_ends - t_counts)
        tl.store(Counts + EXPERTS, tl.sum(t_counts, 0))
        active_res = is_res & (totals > 0)
        a_pos = tl.cumsum(active_res.to(tl.int32)) - 1
        tl.store(Counts + (EXPERTS + 2) + a_pos, experts, active_res)
        tl.store(Counts + (EXPERTS + 1), tl.sum(active_res.to(tl.int32), 0))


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
    x, Codes, Scales, Globals, row, active, WIDTH: tl.constexpr, ROWS: tl.constexpr,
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
        "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
    ).to(tl.uint8)
    r64 = row[:, None].to(tl.int64)
    tl.store(Codes + r64 * (WIDTH // 2) + tl.arange(0, WIDTH // 2)[None, :], packed, active[:, None])
    tl.store(
        Scales + r64 * (WIDTH // 16) + tl.arange(0, WIDTH // 16)[None, :],
        scale.to(tl.uint8, bitcast=True), active[:, None],
    )


@triton.jit
def quantize_rows_fp4(
    X, Codes, Scales, Globals, rows, x_stride,
    WIDTH: tl.constexpr, ROWS: tl.constexpr = 4, ZeroAccum=None,
):
    """Quantize [rows, WIDTH] input activations to NVFP4 and optionally zero int32 accumulator."""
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
        if ZeroAccum is not None:
            tl.store(
                ZeroAccum + row[:, None].to(tl.int64) * WIDTH + col[None, :],
                tl.zeros((ROWS, WIDTH), tl.int32),
                active[:, None],
            )


@triton.jit
def quantize_expert_rows_fp4(
    X, Codes, Scales, Globals, Offsets, ExpertSlots, StageMap,
    WIDTH: tl.constexpr, EXPERTS: tl.constexpr, STAGE_MODE: tl.constexpr, ROWS: tl.constexpr = 4,
):
    """Quantize sorted activation rows belonging to resident (mode 1) or staged-cold (mode 2) experts."""
    slot = tl.program_id(1)
    expert = tl.load(StageMap + EXPERTS + slot) if STAGE_MODE == 2 else slot
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    run = start < end
    if STAGE_MODE == 1:
        run = run & (tl.load(ExpertSlots + expert) >= 0)
    if run:
        stripe = tl.program_id(0)
        n_stripes = tl.num_programs(0)
        col = tl.arange(0, WIDTH)
        r_idx = tl.arange(0, ROWS)
        for begin in tl.range(start + stripe * ROWS, end, n_stripes * ROWS):
            row = begin + r_idx
            active = row < end
            x = tl.load(X + row[:, None].to(tl.int64) * WIDTH + col[None, :], active[:, None], 0.0).to(tl.float32)
            quantize_activation_tile(x, Codes, Scales, Globals, row, active, WIDTH, ROWS)


@triton.jit
def _weight_tile(Bank, n, kk, gg, valid_n, N: tl.constexpr, K: tl.constexpr, EVICTION: tl.constexpr = None):
    n64 = n[:, None].to(tl.int64)
    packed = tl.load(Bank + n64 * (K // 2) + kk[None, :], valid_n[:, None], 0, eviction_policy=EVICTION)
    scales = tl.load(
        Bank + N * (K // 2) + n64 * (K // 16) + gg[None, :], valid_n[:, None], 0, eviction_policy=EVICTION,
    )
    return tl.trans(packed), scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _gate_up_tile_body(
    w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
    ACodes, AScales, AGlobals, ActOut,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, LAYOUT: tl.constexpr,
):
    col = tl.arange(0, 2 * BN)
    n = pn * BN + col % BN
    pair_bank = tl.where(col < BN, w_gate, w_up)
    valid_pair_n = n < N
    out_n = pn * BN + tl.arange(0, BN)
    valid_out_n = out_n < N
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
    dst = tle.gpu.set_layout(ActOut + m[:, None].to(tl.int64) * N + out_n[None, :], LAYOUT)
    tl.store(dst, act.to(tl.bfloat16), m_ok[:, None] & valid_out_n[None, :])


@triton.jit
def grouped_gate_up_swiglu_bf16(
    Resident, Cold, ExpertSlots, Offsets, SortedTokens,
    ACodes, AScales, AGlobals, ActOut,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr,
    EXPERTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    WARPS_M: tl.constexpr = 2, WARPS_N: tl.constexpr = 2,
    STAGE_MODE: tl.constexpr = 0, StageMap=None, StageWeights=None, STAGE_SLOT_BYTES: tl.constexpr = 0,
    TaskOffsets=None,
):
    """Fused W4A4 FP4 gate+up+SwiGLU writing BF16 sorted activations [T*TOP_K, N]."""
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    if STAGE_MODE == 1:
        total_tasks = tl.load(TaskOffsets + EXPERTS)
        tiles_n: tl.constexpr = triton.cdiv(N, BN)
        e_idx = tl.arange(0, EXPERTS)
        e_start = tl.load(TaskOffsets + e_idx)
        e_end = tl.load(TaskOffsets + e_idx + 1)
        for flat_id in tl.range(tl.program_id(0), total_tasks * tiles_n, tl.num_programs(0)):
            task_m = flat_id // tiles_n
            pn = flat_id % tiles_n
            expert = tl.sum(tl.where((task_m >= e_start) & (task_m < e_end), e_idx, 0), 0)
            local_block = task_m - tl.load(TaskOffsets + expert)
            begin = tl.load(Offsets + expert) + local_block * BM
            end = tl.load(Offsets + expert + 1)
            bank = Resident + tl.load(ExpertSlots + expert)
            w_gate = bank + GATE_OFF
            w_up = bank + UP_OFF
            gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            _gate_up_tile_body(
                w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
                ACodes, AScales, AGlobals, ActOut, N, K, BM, BN, BK, STAGES, layout,
            )
        return
    pn = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(StageMap + EXPERTS + slot) if STAGE_MODE == 2 else slot
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    if start >= end:
        return
    if STAGE_MODE == 2:
        bank = StageWeights + slot.to(tl.int64) * STAGE_SLOT_BYTES
    else:
        slot_off = tl.load(ExpertSlots + expert)
        bank = tl.where(slot_off < 0, Cold + (~slot_off), Resident + slot_off)
    w_gate = bank + GATE_OFF
    w_up = bank + UP_OFF
    gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
    gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
    for begin in tl.range(start, end, BM):
        _gate_up_tile_body(
            w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
            ACodes, AScales, AGlobals, ActOut, N, K, BM, BN, BK, 1, layout,
        )


@triton.jit
def _down_expert_body(
    w_down, wscale, pn, start, end, SortedTokens, SortedRoutes, Scores,
    ActCodes, ActScales, ActGlobals, AccumOut,
    TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    LAYOUT: tl.constexpr, FIXED_POINT_SCALE: tl.constexpr = 65536.0,
):
    """Keep K=512 down weights in registers and accumulate weighted int32 fixed-point sums."""
    n = pn * BN + tl.arange(0, BN)
    valid_n = n < N
    kk0 = tl.arange(0, 128)
    gg0 = tl.arange(0, 16)
    kk1 = 128 + tl.arange(0, 128)
    gg1 = 16 + tl.arange(0, 16)
    w0, sw0 = _weight_tile(w_down, n, kk0, gg0, valid_n, N, K, "evict_first")
    w1, sw1 = _weight_tile(w_down, n, kk1, gg1, valid_n, N, K, "evict_first")
    for begin in tl.range(start, end, BM):
        m = begin + tl.arange(0, BM)
        m_ok = m < end
        m64 = m[:, None].to(tl.int64)
        a0 = tl.load(ActCodes + m64 * (K // 2) + kk0[None, :], m_ok[:, None], 0)
        sa0 = tl.load(ActScales + m64 * (K // 16) + gg0[None, :], m_ok[:, None], 0).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a0, sa0, "e2m1", w0, sw0, "e2m1", tl.zeros((BM, BN), tl.float32))
        a1 = tl.load(ActCodes + m64 * (K // 2) + kk1[None, :], m_ok[:, None], 0)
        sa1 = tl.load(ActScales + m64 * (K // 16) + gg1[None, :], m_ok[:, None], 0).to(tl.float8e4nv, bitcast=True)
        acc = tl.dot_scaled(a1, sa1, "e2m1", w1, sw1, "e2m1", acc)
        amax = tl.load(ActGlobals + m, m_ok, 0.0)
        result = acc * (amax[:, None] * wscale)
        tok = tl.load(SortedTokens + m, m_ok, 0)
        route = tl.load(SortedRoutes + m, m_ok, 0)
        score = tl.load(Scores + tok * TOP_K + route, m_ok, 0.0).to(tl.float32)
        weighted = result.to(tl.bfloat16).to(tl.float32) * score[:, None]
        contrib = libdevice.rint(tl.clamp(weighted * FIXED_POINT_SCALE, -268435440.0, 268435440.0)).to(tl.int32)
        out_ptr = tle.gpu.set_layout(AccumOut + tok[:, None].to(tl.int64) * N + n[None, :], LAYOUT)
        tl.atomic_add(out_ptr, contrib, mask=m_ok[:, None] & valid_n[None, :], sem="relaxed")


@triton.jit
def grouped_down_fp4(
    Resident, Cold, ExpertSlots, Offsets, SortedTokens, SortedRoutes, Scores,
    ActCodes, ActScales, ActGlobals, AccumOut,
    DOWN_OFF: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
    WARPS_M: tl.constexpr = 1, WARPS_N: tl.constexpr = 4,
    STAGE_MODE: tl.constexpr = 0, StageMap=None, StageWeights=None, STAGE_SLOT_BYTES: tl.constexpr = 0,
    TaskOffsets=None,
):
    """W4A4 FP4 grouped down projection with compact active-expert list and int32 fixed-point atomics."""
    tl.static_assert(K == 512)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    if STAGE_MODE == 1:
        num_active = tl.load(TaskOffsets + (EXPERTS + 1))
        tiles_n: tl.constexpr = triton.cdiv(N, BN)
        for flat_id in tl.range(tl.program_id(0), num_active * tiles_n, tl.num_programs(0)):
            expert = tl.load(TaskOffsets + (EXPERTS + 2) + (flat_id // tiles_n))
            pn = flat_id % tiles_n
            start = tl.load(Offsets + expert)
            end = tl.load(Offsets + expert + 1)
            w_down = Resident + tl.load(ExpertSlots + expert) + DOWN_OFF
            wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            _down_expert_body(
                w_down, wscale, pn, start, end, SortedTokens, SortedRoutes, Scores,
                ActCodes, ActScales, ActGlobals, AccumOut, TOP_K, N, K, BM, BN, layout,
            )
        return
    pn = tl.program_id(0)
    slot = tl.program_id(1)
    expert = tl.load(StageMap + EXPERTS + slot) if STAGE_MODE == 2 else slot
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    if start >= end:
        return
    if STAGE_MODE == 2:
        bank = StageWeights + slot.to(tl.int64) * STAGE_SLOT_BYTES
    else:
        slot_off = tl.load(ExpertSlots + expert)
        bank = tl.where(slot_off < 0, Cold + (~slot_off), Resident + slot_off)
    w_down = bank + DOWN_OFF
    wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
    _down_expert_body(
        w_down, wscale, pn, start, end, SortedTokens, SortedRoutes, Scores,
        ActCodes, ActScales, ActGlobals, AccumOut, TOP_K, N, K, BM, BN, layout,
    )


@triton.jit
def finalize_routes_fp32(
    Accum, Output, tokens, out_stride,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr, OUT_DTYPE: tl.constexpr,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False, INV_SCALE: tl.constexpr = 1.0 / 65536.0,
):
    """Dequantize int32 fixed-point routed sum and fuse optional gated shared expert."""
    tiles_n: tl.constexpr = triton.cdiv(WIDTH, BLOCK)
    total = tokens * tiles_n
    lane = tl.arange(0, BLOCK)
    for task in tl.range(tl.program_id(0), total, tl.num_programs(0)):
        tok = task // tiles_n
        col = (task % tiles_n) * BLOCK + lane
        valid = col < WIDTH
        acc = tl.load(Accum + tok.to(tl.int64) * WIDTH + col, valid, 0).to(tl.float32) * INV_SCALE
        if HAS_SHARED:
            sg = tl.load(SharedGate + tok.to(tl.int64) * shared_gate_stride).to(tl.float32)
            so = tl.load(SharedOut + tok.to(tl.int64) * shared_stride + col, valid, 0.0).to(tl.float32)
            acc += so * tl.sigmoid(sg)
        tl.store(Output + tok.to(tl.int64) * out_stride + col, acc.to(OUT_DTYPE), valid)


@triton.jit
def combine_routes_fp32(
    Parts, Scores, Output, tokens, out_stride,
    TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr, OUT_DTYPE: tl.constexpr,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False, PDL: tl.constexpr = False,
):
    """Weighted reduction over TOP_K expert outputs (+ optional gated shared expert, batch-invariant)."""
    if PDL:
        pdl.wait()
    tiles_n: tl.constexpr = triton.cdiv(WIDTH, BLOCK)
    total = tokens * tiles_n
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    for task in tl.range(base_tid, total, stride):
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
        if HAS_SHARED:
            sg = tl.load(SharedGate + tok.to(tl.int64) * shared_gate_stride).to(tl.float32)
            so = tl.load(SharedOut + tok.to(tl.int64) * shared_stride + col, valid, 0.0).to(tl.float32)
            acc += so * tl.sigmoid(sg)
        if PDL and task + stride >= total:
            pdl.launch_dependents()
        tl.store(Output + tok.to(tl.int64) * out_stride + col, acc.to(OUT_DTYPE), valid)


@triton.jit
def dispatch_prefill_moe_phase(
    X, Ids, Scores, Slots, Resident, Cold, Output,
    Counts, BlockOffs, Offsets, ExpertSlots, SortedTok, SortedRoute,
    ACodes, AScales, AGlobals, ActBf16, ActCodes, ActScales, ActGlobals, Parts,
    tokens, x_stride, out_stride,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr, DOWN_OFF: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, INTER: tl.constexpr, K: tl.constexpr,
    MAX_BLOCKS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, OUT_DTYPE: tl.constexpr, PHASE: tl.constexpr,
    STAGE_MODE: tl.constexpr = 0, StageMap=None, StageWeights=None, STAGE_SLOT_BYTES: tl.constexpr = 0,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False,
):
    """Unified multi-phase dispatcher for SM120 prefill W4A4 FP4 routed MoE."""
    accum = Parts.to(tl.pointer_type(tl.int32))
    if PHASE == 0:
        count_routes(Ids, Slots, Counts, ExpertSlots, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS)
    elif PHASE == 1:
        prefix_routes(
            Counts, Offsets, BlockOffs, ExpertSlots, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS,
            StageMap, STAGE_MODE, BM,
        )
    elif PHASE == 2:
        scatter_routes(Ids, BlockOffs, SortedTok, SortedRoute, tokens, TOP_K, 512, MAX_BLOCKS)
    elif PHASE == 3:
        quantize_rows_fp4(X, ACodes, AScales, AGlobals, tokens, x_stride, K, 4, accum)
    elif PHASE == 4:
        grouped_gate_up_swiglu_bf16(
            Resident, Cold, ExpertSlots, Offsets, SortedTok,
            ACodes, AScales, AGlobals, ActBf16,
            GATE_OFF, UP_OFF, EXPERTS, INTER, K, BM, BN, BK, STAGES, 2, 2,
            STAGE_MODE, StageMap, StageWeights, STAGE_SLOT_BYTES, Counts,
        )
    elif PHASE == 5:
        if STAGE_MODE == 0:
            quantize_rows_fp4(ActBf16, ActCodes, ActScales, ActGlobals, tokens * TOP_K, INTER, INTER, 4)
        else:
            quantize_expert_rows_fp4(
                ActBf16, ActCodes, ActScales, ActGlobals, Offsets, ExpertSlots, StageMap,
                INTER, EXPERTS, STAGE_MODE, 4,
            )
    elif PHASE == 6:
        grouped_down_fp4(
            Resident, Cold, ExpertSlots, Offsets, SortedTok, SortedRoute, Scores,
            ActCodes, ActScales, ActGlobals, accum,
            DOWN_OFF, EXPERTS, TOP_K, K, INTER, 32, 128, 1, 4,
            STAGE_MODE, StageMap, StageWeights, STAGE_SLOT_BYTES, Counts,
        )
    else:
        finalize_routes_fp32(
            accum, Output, tokens, out_stride, K, 256, OUT_DTYPE,
            SharedOut, SharedGate, shared_stride, shared_gate_stride, HAS_SHARED,
        )
