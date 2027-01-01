# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 native W4A4 FP4 Tensor Core grouped MoE kernels for prefill with async cold staging."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4 import (
    nvfp4_prefetched_dot,
    pack_prescaled_activation,
    quantize_activation_tile,
    quantize_rows_fp4,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.route_epilogue import finalize_routes_fp32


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
    MATERIALIZE_TASKS: tl.constexpr = False,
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
        # Reuse the retired count storage for the resident row-tile prefix.
        tl.static_assert(EXPERTS * MAX_BLOCKS >= EXPERTS + 1)
        tl.debug_barrier()
        t_counts = tl.cdiv(tl.where(is_res, totals, 0), TASK_BM)
        t_starts = tl.cumsum(t_counts) - t_counts
        tl.store(Counts + experts, t_starts)
        tl.store(Counts + EXPERTS, tl.sum(t_counts, 0))
        if MATERIALIZE_TASKS:
            tl.static_assert(2 * EXPERTS + triton.cdiv(MAX_BLOCKS * BLOCK, TASK_BM) <= EXPERTS * MAX_BLOCKS)
            for tile in tl.range(tl.max(t_counts, 0)):
                tl.store(Counts + EXPERTS + 1 + t_starts + tile, experts, tile < t_counts)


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
    mask = None if valid_n is None else valid_n[:, None]
    other = None if valid_n is None else 0
    packed = tl.load(Bank + n64 * (K // 2) + kk[None, :], mask, other, eviction_policy=EVICTION)
    scales = tl.load(
        Bank + N * (K // 2) + n64 * (K // 16) + gg[None, :], mask, other, eviction_policy=EVICTION,
    )
    return tl.trans(packed), scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def _gate_up_prefetch(
    w_gate, w_up, pn, source, live, ACodes, AScales,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    LAYOUT: tl.constexpr,
):
    paired = tl.arange(0, 2 * BN)
    n = pn * BN + paired % BN
    bank = tl.where(paired < BN, w_gate, w_up)
    a_ptr = ACodes + source.to(tl.int64) * (K // 2)
    sa_ptr = AScales + source.to(tl.int64) * (K // 16)
    # The expert-bank component offsets and row strides preserve the copy alignment.
    b_ptr = tl.multiple_of(bank + n.to(tl.int64) * (K // 2), 16)
    sb_ptr = tl.multiple_of(bank + N * (K // 2) + n.to(tl.int64) * (K // 16), 8)
    return nvfp4_prefetched_dot(a_ptr, sa_ptr, b_ptr, sb_ptr, live, K, BM, 2 * BN, BK, STAGES, LAYOUT)


@triton.jit
def _gate_up_tile_body(
    w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
    ACodes, AScales, AGlobals, ActOut, ActScales,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    STAGES: tl.constexpr, LAYOUT: tl.constexpr, ACT_PRE_SCALE: tl.constexpr,
):
    out_n = pn * BN + tl.arange(0, BN)
    valid_out_n = out_n < N
    m = begin + tl.arange(0, BM)
    m_ok = m < end
    source = tl.load(SortedTokens + m, m_ok, 0)
    staged: tl.constexpr = (STAGES == 2 or STAGES == 3) and K >= BK * STAGES
    if staged and BM == 64 and BN == 64 and BK == 128 and N % BN == 0 and K % BK == 0:
        acc = _gate_up_prefetch(w_gate, w_up, pn, source, m_ok, ACodes, AScales, N, K, BM, BN, BK, STAGES, LAYOUT)
    else:
        col = tl.arange(0, 2 * BN)
        n = pn * BN + col % BN
        pair_bank = tl.where(col < BN, w_gate, w_up)
        acc = tl.zeros((BM, 2 * BN), tl.float32)
        mask_n = None if N % BN == 0 else n < N
        for k_step in tl.range(0, K // BK, num_stages=STAGES):
            kk = k_step * (BK // 2) + tl.arange(0, BK // 2)
            gg = k_step * (BK // 16) + tl.arange(0, BK // 16)
            w, sw = _weight_tile(pair_bank[:, None], n, kk, gg, mask_n, N, K, "evict_first")
            a = tl.load(ACodes + source[:, None].to(tl.int64) * (K // 2) + kk[None, :], m_ok[:, None], 0)
            sa = tl.load(AScales + source[:, None].to(tl.int64) * (K // 16) + gg[None, :], m_ok[:, None], 0)
            acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", w, sw, "e2m1", acc)
    gate_res, up_res = tl.split(acc.reshape(BM, 2, BN).permute(0, 2, 1))
    amax = tl.load(AGlobals + source, m_ok, 0.0)
    gate_res *= amax[:, None] * gs_gate
    up_res *= amax[:, None] * gs_up
    act = ((gate_res * tl.sigmoid(gate_res)) * up_res).to(tl.bfloat16)
    if ACT_PRE_SCALE != 0.0:
        packed, scale = pack_prescaled_activation(act, BM, BN, ACT_PRE_SCALE)
        row = m[:, None].to(tl.int64)
        pair = pn * (BN // 2) + tl.arange(0, BN // 2)
        group = pn * (BN // 16) + tl.arange(0, BN // 16)
        tl.store(ActOut + row * (N // 2) + pair[None, :], packed,
                 m_ok[:, None] & (pair[None, :] < N // 2))
        tl.store(ActScales + row * (N // 16) + group[None, :], scale,
                 m_ok[:, None] & (group[None, :] < N // 16))
    else:
        dst = tle.gpu.set_layout(ActOut + m[:, None].to(tl.int64) * N + out_n[None, :], LAYOUT)
        tl.store(dst, act, m_ok[:, None] & valid_out_n[None, :])


@triton.jit
def _resident_task(TaskOffsets, task_m, EXPERTS: tl.constexpr, MATERIALIZED: tl.constexpr):
    if MATERIALIZED:
        expert = tl.load(TaskOffsets + EXPERTS + 1 + task_m)
    else:
        e_idx = tl.arange(0, EXPERTS)
        e_start = tl.load(TaskOffsets + e_idx)
        e_end = tl.load(TaskOffsets + e_idx + 1)
        expert = tl.sum(tl.where((task_m >= e_start) & (task_m < e_end), e_idx, 0), 0)
    return expert, task_m - tl.load(TaskOffsets + expert)


@triton.jit
def _resident_gate_up_tile(
    flat_id, Resident, ExpertSlots, Offsets, TaskOffsets, SortedTokens, ACodes, AScales, AGlobals, ActOut, ActScales,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr, EXPERTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    LAYOUT: tl.constexpr, ACT_PRE_SCALE: tl.constexpr,
):
    tiles_n: tl.constexpr = triton.cdiv(N, BN)
    task_m = flat_id // tiles_n
    pn = flat_id % tiles_n
    expert, local_block = _resident_task(TaskOffsets, task_m, EXPERTS, ACT_PRE_SCALE != 0.0)
    begin = tl.load(Offsets + expert) + local_block * BM
    end = tl.load(Offsets + expert + 1)
    bank = Resident + tl.load(ExpertSlots + expert)
    w_gate = bank + GATE_OFF
    w_up = bank + UP_OFF
    gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
    gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
    _gate_up_tile_body(
        w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
        ACodes, AScales, AGlobals, ActOut, ActScales, N, K, BM, BN, BK, STAGES, LAYOUT, ACT_PRE_SCALE,
    )


@triton.jit
def grouped_gate_up_swiglu_bf16(
    Resident, Cold, ExpertSlots, Offsets, SortedTokens,
    ACodes, AScales, AGlobals, ActOut,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr,
    EXPERTS: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    WARPS_M: tl.constexpr = 2, WARPS_N: tl.constexpr = 2,
    STAGE_MODE: tl.constexpr = 0, StageMap=None, StageWeights=None, STAGE_SLOT_BYTES: tl.constexpr = 0,
    TaskOffsets=None, DIRECT_RESIDENT_GRID: tl.constexpr = False,
    ActScales=None, ACT_PRE_SCALE: tl.constexpr = 0.0,
):
    """Fused W4A4 gate/up and SwiGLU with optional register-only NVFP4 packing."""
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    if STAGE_MODE == 1:
        total_tasks = tl.load(TaskOffsets + EXPERTS)
        tiles_n: tl.constexpr = triton.cdiv(N, BN)
        flat_id = tl.program_id(0)
        if DIRECT_RESIDENT_GRID:
            if flat_id < total_tasks * tiles_n:
                _resident_gate_up_tile(
                    flat_id, Resident, ExpertSlots, Offsets, TaskOffsets, SortedTokens, ACodes, AScales, AGlobals,
                    ActOut, ActScales, GATE_OFF, UP_OFF, EXPERTS, N, K, BM, BN, BK, STAGES, layout, ACT_PRE_SCALE,
                )
        else:
            for task in tl.range(flat_id, total_tasks * tiles_n, tl.num_programs(0)):
                _resident_gate_up_tile(
                    task, Resident, ExpertSlots, Offsets, TaskOffsets, SortedTokens, ACodes, AScales, AGlobals,
                    ActOut, ActScales, GATE_OFF, UP_OFF, EXPERTS, N, K, BM, BN, BK, STAGES, layout, ACT_PRE_SCALE,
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
    stages: tl.constexpr = STAGES if BM == 64 and BN == 64 and BK == 128 else 1
    for begin in tl.range(start, end, BM):
        _gate_up_tile_body(
            w_gate, w_up, gs_gate, gs_up, pn, begin, end, SortedTokens,
            ACodes, AScales, AGlobals, ActOut, ActScales, N, K, BM, BN, BK, stages, layout, ACT_PRE_SCALE,
        )


@triton.jit
def _down_tile(
    w_down, wscale, pn, begin, end, SortedTokens, SortedRoutes, Scores, ActCodes, ActScales, ActGlobals, AccumOut,
    TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    BK: tl.constexpr, STAGES: tl.constexpr, LAYOUT: tl.constexpr, ACT_PRE_SCALE: tl.constexpr,
    BF16_ATOMIC: tl.constexpr,
):
    n = pn * BN + tl.arange(0, BN)
    m = begin + tl.arange(0, BM)
    live = m < end
    a_ptr = ActCodes + m.to(tl.int64) * (K // 2)
    sa_ptr = ActScales + m.to(tl.int64) * (K // 16)
    if ACT_PRE_SCALE != 0.0 and N % BN == 0:
        b_ptr = tl.multiple_of(w_down + n.to(tl.int64) * (K // 2), 16)
        sb_ptr = tl.multiple_of(w_down + N * (K // 2) + n.to(tl.int64) * (K // 16), 8)
        acc = nvfp4_prefetched_dot(a_ptr, sa_ptr, b_ptr, sb_ptr, live, K, BM, BN, BK, STAGES, LAYOUT)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
        for step in tl.range(K // BK, num_stages=STAGES):
            kk = step * (BK // 2) + tl.arange(0, BK // 2)
            gg = step * (BK // 16) + tl.arange(0, BK // 16)
            w, sw = _weight_tile(w_down, n, kk, gg, n < N, N, K, "evict_first")
            a = tl.load(a_ptr[:, None] + kk[None, :], live[:, None], 0)
            sa = tl.load(sa_ptr[:, None] + gg[None, :], live[:, None], 0)
            acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", w, sw, "e2m1", acc)
    tok = tl.load(SortedTokens + m, live, 0)
    route = tl.load(SortedRoutes + m, live, 0)
    score = tl.load(Scores + tok * TOP_K + route, live, 0.0).to(tl.float32)
    if ACT_PRE_SCALE != 0.0:
        projected = acc * (wscale / ACT_PRE_SCALE)
    else:
        projected = acc * (tl.load(ActGlobals + m, live, 0.0)[:, None] * wscale)
    value = projected.to(tl.bfloat16).to(tl.float32) * score[:, None]
    if BF16_ATOMIC:
        tl.static_assert(N % 2 == 0)
        lo, hi = tl.split(value.to(tl.bfloat16).to(tl.uint16, bitcast=True).reshape(BM, BN // 2, 2))
        packed = lo.to(tl.uint32) | (hi.to(tl.uint32) << 16)
        pair = pn * (BN // 2) + tl.arange(0, BN // 2)
        out_ptr = AccumOut.to(tl.pointer_type(tl.uint32)) + tok[:, None].to(tl.int64) * (N // 2) + pair[None, :]
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.u32 p, $3, 0; @p red.relaxed.gpu.global.add.noftz.bf16x2 [$1], $2;"
            " mov.u32 $0, 0; }", "=r,l,r,r",
            [out_ptr, packed, (live[:, None] & (pair[None, :] < N // 2)).to(tl.int32)],
            dtype=tl.int32, is_pure=False, pack=1,
        )
    else:
        contrib = libdevice.rint(tl.clamp(value * 65536.0, -268435440.0, 268435440.0)).to(tl.int32)
        out_ptr = tle.gpu.set_layout(AccumOut + tok[:, None].to(tl.int64) * N + n[None, :], LAYOUT)
        if ACT_PRE_SCALE != 0.0:
            tl.inline_asm_elementwise(
                "{ .reg .pred p; setp.ne.u32 p, $3, 0; @p red.relaxed.gpu.global.add.s32 [$1], $2;"
                " mov.u32 $0, 0; }", "=r,l,r,r",
                [out_ptr, contrib, (live[:, None] & (n[None, :] < N)).to(tl.int32)],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        else:
            tl.atomic_add(out_ptr, contrib, live[:, None] & (n[None, :] < N), sem="relaxed")


@triton.jit
def grouped_down_fp4(
    Resident, Cold, ExpertSlots, Offsets, SortedTokens, SortedRoutes, Scores,
    ActCodes, ActScales, ActGlobals, AccumOut, DOWN_OFF: tl.constexpr,
    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    WARPS_M: tl.constexpr = 1, WARPS_N: tl.constexpr = 4,
    STAGE_MODE: tl.constexpr = 0, StageMap=None, StageWeights=None, STAGE_SLOT_BYTES: tl.constexpr = 0,
    TaskOffsets=None, DIRECT_RESIDENT_GRID: tl.constexpr = False,
    ACT_PRE_SCALE: tl.constexpr = 0.0, BF16_ATOMIC: tl.constexpr = False, RESIDENT_BM: tl.constexpr = 64,
):
    """Project routed rows and accumulate their weighted down contributions."""
    tl.static_assert(K % BK == 0)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WARPS_M, WARPS_N], [16, 8])
    if STAGE_MODE == 1:
        tiles_n: tl.constexpr = triton.cdiv(N, BN)
        task = tl.program_id(0)
        total_tasks = tl.load(TaskOffsets + EXPERTS)
        total = total_tasks * tiles_n
        limit = tl.minimum(total, task + 1) if DIRECT_RESIDENT_GRID else total
        for flat in tl.range(task, limit, tl.num_programs(0)):
            # Keep all routed rows in the same output-column tile together.
            pn = (flat.to(tl.uint32) // total_tasks.to(tl.uint32)).to(tl.int32)
            task_m = flat - pn * total_tasks
            expert, local_block = _resident_task(TaskOffsets, task_m, EXPERTS, ACT_PRE_SCALE != 0.0)
            start = tl.load(Offsets + expert) + local_block * RESIDENT_BM
            end = tl.minimum(start + RESIDENT_BM, tl.load(Offsets + expert + 1))
            w_down = Resident + tl.load(ExpertSlots + expert) + DOWN_OFF
            wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            for begin in tl.range(start, end, BM):
                _down_tile(
                    w_down, wscale, pn, begin, end, SortedTokens, SortedRoutes, Scores,
                    ActCodes, ActScales, ActGlobals, AccumOut, TOP_K, N, K, BM, BN, BK, STAGES, layout,
                    ACT_PRE_SCALE, BF16_ATOMIC,
                )
        return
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
    for begin in tl.range(start, end, BM):
        _down_tile(
            w_down, wscale, tl.program_id(0), begin, end, SortedTokens, SortedRoutes, Scores,
            ActCodes, ActScales, ActGlobals, AccumOut, TOP_K, N, K, BM, BN, BK, STAGES, layout,
            ACT_PRE_SCALE, BF16_ATOMIC,
        )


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
    Residual=None, residual_stride=0, PROJECT_GATE: tl.constexpr = False,
    GATE_WARPS: tl.constexpr = 4, DOWN_WARPS: tl.constexpr = 4,
    DOWN_BM: tl.constexpr = 32, DOWN_BN: tl.constexpr = 64, DOWN_BK: tl.constexpr = 256,
    DOWN_STAGES: tl.constexpr = 2, QUANT_ROWS: tl.constexpr = 4,
    DIRECT_RESIDENT_GRID: tl.constexpr = False, ACT_PRE_SCALE: tl.constexpr = 0.0, BF16_ATOMIC: tl.constexpr = False,
):
    """Unified multi-phase dispatcher for SM120 prefill W4A4 FP4 routed MoE."""
    tl.static_assert(ACT_PRE_SCALE == 0.0 or BM == DOWN_BM)
    accum = Parts if BF16_ATOMIC else Parts.to(tl.pointer_type(tl.int32))
    if PHASE == 0:
        count_routes(Ids, Slots, Counts, ExpertSlots, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS)
    elif PHASE == 1:
        prefix_routes(
            Counts, Offsets, BlockOffs, ExpertSlots, tokens, TOP_K, EXPERTS, 512, MAX_BLOCKS,
            StageMap, STAGE_MODE, BM, ACT_PRE_SCALE != 0.0,
        )
    elif PHASE == 2:
        scatter_routes(Ids, BlockOffs, SortedTok, SortedRoute, tokens, TOP_K, 512, MAX_BLOCKS)
    elif PHASE == 3:
        quantize_rows_fp4(X, ACodes, AScales, AGlobals, tokens, x_stride, K, 4, accum)
    elif PHASE == 4:
        grouped_gate_up_swiglu_bf16(
            Resident, Cold, ExpertSlots, Offsets, SortedTok,
            ACodes, AScales, AGlobals, ActCodes if ACT_PRE_SCALE != 0.0 else ActBf16,
            GATE_OFF, UP_OFF, EXPERTS, INTER, K, BM, BN, BK, STAGES, 2, GATE_WARPS // 2,
            STAGE_MODE, StageMap, StageWeights, STAGE_SLOT_BYTES, Counts, DIRECT_RESIDENT_GRID,
            ActScales, ACT_PRE_SCALE,
        )
    elif PHASE == 5:
        if STAGE_MODE == 0:
            quantize_rows_fp4(ActBf16, ActCodes, ActScales, ActGlobals, tokens * TOP_K, INTER, INTER, QUANT_ROWS)
        else:
            quantize_expert_rows_fp4(
                ActBf16, ActCodes, ActScales, ActGlobals, Offsets, ExpertSlots, StageMap,
                INTER, EXPERTS, STAGE_MODE, QUANT_ROWS,
            )
    elif PHASE == 6:
        grouped_down_fp4(
            Resident, Cold, ExpertSlots, Offsets, SortedTok, SortedRoute, Scores,
            ActCodes, ActScales, ActGlobals, accum,
            DOWN_OFF, EXPERTS, TOP_K, K, INTER, DOWN_BM, DOWN_BN, DOWN_BK, DOWN_STAGES,
            2 if ACT_PRE_SCALE != 0.0 else 1, DOWN_WARPS // 2 if ACT_PRE_SCALE != 0.0 else DOWN_WARPS,
            STAGE_MODE, StageMap, StageWeights, STAGE_SLOT_BYTES, Counts, DIRECT_RESIDENT_GRID,
            ACT_PRE_SCALE, BF16_ATOMIC, BM,
        )
    else:
        finalize_routes_fp32(
            accum, Output, tokens, out_stride, K, 256, OUT_DTYPE,
            SharedOut, SharedGate, shared_stride, shared_gate_stride, HAS_SHARED,
            INV_SCALE=1.0 if BF16_ATOMIC else 1.0 / 65536.0, Residual=Residual, residual_stride=residual_stride,
            GateInput=X, x_stride=x_stride, PROJECT_GATE=PROJECT_GATE,
        )
