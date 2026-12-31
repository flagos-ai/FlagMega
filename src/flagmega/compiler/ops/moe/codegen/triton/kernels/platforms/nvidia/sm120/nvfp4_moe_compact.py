# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 compact W4A4 FP4 Tensor Core grouped MoE kernels for small token windows (1..16)."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_prefill import (
    _weight_tile,
    combine_routes_fp32,
    quantize_activation_tile,
    quantize_rows_fp4,
)


@triton.jit
def compact_route_plan(
    Ids, Slots, Resident, Stage, Cold,
    Offsets, SortedTokens, SortedRoutes, ExpertBases, UniqueCount,
    tokens, TOP_K: tl.constexpr, SLOT_BYTES: tl.constexpr, ROUTE_CAP: tl.constexpr = 128,
    PDL: tl.constexpr = True,
):
    """Single-CTA sort of up to 128 route pairs split into resident (tier 0) and cold (tier 1) lists."""
    if PDL:
        pdl.wait()
    route_count = tokens * TOP_K
    bits: tl.constexpr = 7 if ROUTE_CAP == 128 else 6
    mask: tl.constexpr = ROUTE_CAP - 1
    lane = tl.arange(0, ROUTE_CAP)
    live = lane < route_count
    ids = tl.load(Ids + lane, live, 65535).to(tl.int32)
    key = tl.sort((ids << bits) | lane, descending=False)
    expert = key >> bits
    pair = key & mask
    prev = tl.gather(expert, tl.maximum(lane - 1, 0), 0)
    head = live & ((lane == 0) | (expert != prev))
    group = tl.cumsum(head.to(tl.int32)) - 1
    unique = tl.sum(head.to(tl.int32), 0)
    tl.store(Offsets + group, lane, head)
    tl.store(Offsets + unique, route_count)
    tl.store(SortedTokens + lane, pair // TOP_K, live)
    tl.store(SortedRoutes + lane, pair % TOP_K, live)

    slot_mask: tl.constexpr = (1 << 62) - 1
    slot_off = tl.load(Slots + pair, head, 0)
    is_neg = slot_off < 0
    is_cold = is_neg | ((slot_off >> 62) != 0)
    tok = pair // TOP_K
    route = pair % TOP_K
    cold_ptr = tl.where(
        tok == 0,
        Stage.to(tl.int64) + route.to(tl.int64) * SLOT_BYTES,
        Cold.to(tl.int64) + (~slot_off),
    )
    clean_off = slot_off & slot_mask
    base_ptr = tl.where(is_neg, cold_ptr, Resident.to(tl.int64) + clean_off)
    tl.store(ExpertBases + group, base_ptr, head)

    res_head = head & (~is_cold)
    cold_head = head & is_cold
    res_rank = tl.cumsum(res_head.to(tl.int32)) - 1
    cold_rank = tl.cumsum(cold_head.to(tl.int32)) - 1
    res_count = tl.sum(res_head.to(tl.int32), 0)
    cold_count = tl.sum(cold_head.to(tl.int32), 0)
    tl.store(Offsets + 129 + res_rank, group, res_head)
    tl.store(Offsets + 257 + cold_rank, group, cold_head)
    if PDL:
        pdl.launch_dependents()
    tl.store(UniqueCount + 0, res_count)
    tl.store(UniqueCount + 1, cold_count)


@triton.jit
def compact_gate_up_swiglu_fp4(
    Offsets, SortedTokens, ExpertBases, UniqueCount,
    ACodes, AScales, AGlobals, ActOut,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 256, STAGES: tl.constexpr = 3,
    TIER: tl.constexpr = 0, PDL: tl.constexpr = True,
):
    """Fused W4A4 FP4 gate+up+SwiGLU over deduplicated resident (tier 0) or cold (tier 1) experts."""
    if PDL:
        pdl.wait()
    count = tl.load(UniqueCount + TIER)
    if count == 0:
        if PDL:
            pdl.launch_dependents()
        return
    list_base: tl.constexpr = 129 if TIER == 0 else 257
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    total = count * tiles_n
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    col = tl.arange(0, 2 * BN)
    out_n_off = tl.arange(0, BN)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, 4], [16, 8])
    for task in tl.range(base_tid, total, stride):
        rank = task // tiles_n
        pn = task % tiles_n
        group = tl.load(Offsets + list_base + rank)
        start = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        bank = tl.load(ExpertBases + group).to(tl.pointer_type(tl.uint8))
        w_gate = bank + GATE_OFF
        w_up = bank + UP_OFF
        gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        n = pn * BN + col % BN
        pair_bank = tl.where(col < BN, w_gate, w_up)
        valid_pair_n = n < N
        out_n = pn * BN + out_n_off
        valid_out_n = out_n < N
        m = start + tl.arange(0, BM)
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
        if PDL and task + stride >= total:
            pdl.launch_dependents()
        tl.store(dst, act.to(tl.bfloat16), m_ok[:, None] & valid_out_n[None, :])


@triton.jit
def compact_quantize_act_fp4(
    Offsets, UniqueCount, ActIn, ActCodes, ActScales, ActGlobals,
    WIDTH: tl.constexpr, ROWS: tl.constexpr = 4, TIER: tl.constexpr = 0, PDL: tl.constexpr = True,
):
    """Quantize sorted SwiGLU activations belonging to resident (tier 0) or cold (tier 1) experts."""
    if PDL:
        pdl.wait()
        pdl.launch_dependents()
    count = tl.load(UniqueCount + TIER)
    if count == 0:
        return
    list_base: tl.constexpr = 129 if TIER == 0 else 257
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    col = tl.arange(0, WIDTH)
    r_idx = tl.arange(0, ROWS)
    for rank in tl.range(base_tid, count, stride):
        group = tl.load(Offsets + list_base + rank)
        start = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        for begin in tl.range(start, end, ROWS):
            row = begin + r_idx
            active = row < end
            x = tl.load(ActIn + row[:, None].to(tl.int64) * WIDTH + col[None, :], active[:, None], 0.0).to(tl.float32)
            quantize_activation_tile(x, ActCodes, ActScales, ActGlobals, row, active, WIDTH, ROWS)


@triton.jit
def compact_down_fp4(
    Offsets, SortedTokens, SortedRoutes, ExpertBases, UniqueCount,
    ActCodes, ActScales, ActGlobals, PartsOut,
    DOWN_OFF: tl.constexpr, TOP_K: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr = 16, BN: tl.constexpr = 64, BK: tl.constexpr = 256, STAGES: tl.constexpr = 2,
    TIER: tl.constexpr = 0, PDL: tl.constexpr = True,
):
    """Pipelined W4A4 FP4 down projection over resident (tier 0) or cold (tier 1) experts."""
    tl.static_assert(K == 512)
    if PDL:
        pdl.wait()
    count = tl.load(UniqueCount + TIER)
    if count == 0:
        if PDL:
            pdl.launch_dependents()
        return
    list_base: tl.constexpr = 129 if TIER == 0 else 257
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    total = count * tiles_n
    base_tid = tl.program_id(0)
    stride = tl.num_programs(0)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, 4], [16, 8])
    for task in tl.range(base_tid, total, stride):
        rank = task // tiles_n
        pn = task % tiles_n
        group = tl.load(Offsets + list_base + rank)
        start = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        bank = tl.load(ExpertBases + group).to(tl.pointer_type(tl.uint8))
        w_down = bank + DOWN_OFF
        wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        n = pn * BN + tl.arange(0, BN)
        valid_n = n < N
        m = start + tl.arange(0, BM)
        m_ok = m < end
        acc = tl.zeros((BM, BN), tl.float32)
        for k_step in tl.range(0, K // BK, num_stages=STAGES):
            kk = k_step * (BK // 2) + tl.arange(0, BK // 2)
            gg = k_step * (BK // 16) + tl.arange(0, BK // 16)
            w, sw = _weight_tile(w_down, n, kk, gg, valid_n, N, K, "evict_first")
            a = tl.load(ActCodes + m[:, None].to(tl.int64) * (K // 2) + kk[None, :], m_ok[:, None], 0)
            sa = tl.load(ActScales + m[:, None].to(tl.int64) * (K // 16) + gg[None, :], m_ok[:, None], 0).to(
                tl.float8e4nv, bitcast=True,
            )
            acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
        amax = tl.load(ActGlobals + m, m_ok, 0.0)
        result = acc * (amax[:, None] * wscale)
        tok = tl.load(SortedTokens + m, m_ok, 0)
        route = tl.load(SortedRoutes + m, m_ok, 0)
        dest = tok * TOP_K + route
        out_ptr = tle.gpu.set_layout(PartsOut + dest[:, None].to(tl.int64) * N + n[None, :], layout)
        if PDL and task + stride >= total:
            pdl.launch_dependents()
        tl.store(out_ptr, result.to(tl.bfloat16), m_ok[:, None] & valid_n[None, :])


@triton.jit
def compact_route_plan_and_quant_x(
    X, Ids, Slots, Resident, Stage, Cold,
    Offsets, SortedTokens, SortedRoutes, ExpertBases, UniqueCount,
    ACodes, AScales, AGlobals,
    tokens, x_stride, TOP_K: tl.constexpr, K: tl.constexpr, SLOT_BYTES: tl.constexpr,
    ROUTE_CAP: tl.constexpr = 128, PDL: tl.constexpr = True,
):
    """Fused route sort/tier split (CTA 0) and FP4 activation quantization (CTAs 1..N)."""
    pid = tl.program_id(0)
    if pid == 0:
        compact_route_plan(
            Ids, Slots, Resident, Stage, Cold,
            Offsets, SortedTokens, SortedRoutes, ExpertBases, UniqueCount,
            tokens, TOP_K, SLOT_BYTES, ROUTE_CAP, PDL,
        )
    else:
        if PDL:
            pdl.wait()
            pdl.launch_dependents()
        total_tiles = tl.cdiv(tokens, 4)
        col = tl.arange(0, K)
        r_idx = tl.arange(0, 4)
        for tile in tl.range(pid - 1, total_tiles, tl.num_programs(0) - 1):
            row = tile * 4 + r_idx
            active = row < tokens
            x = tl.load(X + row[:, None].to(tl.int64) * x_stride + col[None, :], active[:, None], 0.0).to(tl.float32)
            quantize_activation_tile(x, ACodes, AScales, AGlobals, row, active, K, 4)


@triton.jit
def dispatch_compact_moe_phase(
    X, Ids, Scores, Stage, Slots, Resident, Cold, Output,
    Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
    ACodes, AScales, AGlobals, ActBf16, ActCodes, ActScales, ActGlobals, Parts,
    tokens, x_stride, out_stride,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr, DOWN_OFF: tl.constexpr, SLOT_BYTES: tl.constexpr,
    TOP_K: tl.constexpr, INTER: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    OUT_DTYPE: tl.constexpr, PHASE: tl.constexpr,
    SharedOut=None, SharedGate=None, shared_stride=0, shared_gate_stride=1,
    HAS_SHARED: tl.constexpr = False, PDL: tl.constexpr = False,
):
    """Unified multi-phase dispatcher for SM120 compact M<=16 W4A4 FP4 routed MoE with resident/cold split."""
    if PHASE == 0:
        compact_route_plan_and_quant_x(
            X, Ids, Slots, Resident, Stage, Cold,
            Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
            ACodes, AScales, AGlobals,
            tokens, x_stride, TOP_K, K, SLOT_BYTES, 128, PDL,
        )
    elif PHASE == 1:
        quantize_rows_fp4(X, ACodes, AScales, AGlobals, tokens, x_stride, K, 4)
    elif PHASE == 2:
        compact_gate_up_swiglu_fp4(
            Offsets, SortedTok, ExpertBases, UniqueCount, ACodes, AScales, AGlobals, ActBf16,
            GATE_OFF, UP_OFF, INTER, K, BM, BN, BK, STAGES, 0, PDL,
        )
    elif PHASE == 3:
        compact_quantize_act_fp4(Offsets, UniqueCount, ActBf16, ActCodes, ActScales, ActGlobals, INTER, 4, 0, PDL)
    elif PHASE == 4:
        compact_down_fp4(
            Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
            ActCodes, ActScales, ActGlobals, Parts, DOWN_OFF, TOP_K, K, INTER, BM, 64, 256, 2, 0, PDL,
        )
    elif PHASE == 5:
        compact_gate_up_swiglu_fp4(
            Offsets, SortedTok, ExpertBases, UniqueCount, ACodes, AScales, AGlobals, ActBf16,
            GATE_OFF, UP_OFF, INTER, K, BM, BN, BK, STAGES, 1, PDL,
        )
    elif PHASE == 6:
        compact_quantize_act_fp4(Offsets, UniqueCount, ActBf16, ActCodes, ActScales, ActGlobals, INTER, 4, 1, PDL)
    elif PHASE == 7:
        compact_down_fp4(
            Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
            ActCodes, ActScales, ActGlobals, Parts, DOWN_OFF, TOP_K, K, INTER, BM, 64, 256, 2, 1, PDL,
        )
    else:
        combine_routes_fp32(
            Parts, Scores, Output, tokens, out_stride, TOP_K, K, 256, OUT_DTYPE,
            SharedOut, SharedGate, shared_stride, shared_gate_stride, HAS_SHARED, PDL,
        )
