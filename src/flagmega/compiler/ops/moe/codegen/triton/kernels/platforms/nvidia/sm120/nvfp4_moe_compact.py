# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 compact W4A4 FP4 Tensor Core grouped MoE kernels for small token windows (1..16)."""

from __future__ import annotations

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.fp4_dequant import decode_e2m1
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4 import (
    pack_prescaled_activation,
    quantize_activation_tile,
    quantize_rows_fp4,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_moe_prefill import (
    _weight_tile,
)
from flagmega.compiler.ops.moe.codegen.triton.kernels.platforms.nvidia.sm120.route_epilogue import combine_routes_fp32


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
def _compact_gemv(
    Bank, ACodes, AScales, source, n, live, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Dot one quantized activation row with packed NVFP4 weights."""
    acc = tl.zeros((BN, BK // 2), tl.float32)
    for step in tl.range(0, K // BK):
        kk = step * (BK // 2) + tl.arange(0, BK // 2)
        gg = step * (BK // 16) + tl.arange(0, BK // 16)
        w, sw = _weight_tile(Bank[:, None], n, kk, gg, live, N, K, "evict_first")
        a = tl.load(ACodes + source.to(tl.int64) * (K // 2) + kk).to(tl.int32)
        sa = tl.load(AScales + source.to(tl.int64) * (K // 16) + gg).to(tl.float8e4nv, bitcast=True)
        scale = sw.to(tl.float32) * sa[None, :].to(tl.float32)
        scale = tl.broadcast_to(scale[:, :, None], (BN, BK // 16, 8)).reshape(BN, BK // 2)
        w = tl.trans(w).to(tl.int32)
        lo = decode_e2m1(w & 15) * decode_e2m1(a[None, :] & 15)
        hi = decode_e2m1((w >> 4) & 15) * decode_e2m1((a[None, :] >> 4) & 15)
        acc = tl.fma(lo + hi, scale, acc)
    return tl.sum(acc, 1)


@triton.jit
def _gate_up_gemv(
    WGate, WUp, ACodes, AScales, AGlobals, SortedTokens, start, end,
    ActCodes, ActScales, ActGlobals, scratch, N: tl.constexpr, K: tl.constexpr, WARPS: tl.constexpr,
):
    TILE: tl.constexpr = min(N, WARPS * 128)
    col = tl.arange(0, TILE)
    bank_bytes: tl.constexpr = N * (K // 2 + K // 16)
    gs_gate = tl.load((WGate + bank_bytes).to(tl.pointer_type(tl.float32)))
    gs_up = tl.load((WUp + bank_bytes).to(tl.pointer_type(tl.float32)))
    for m in tl.range(start, end):
        source = tl.load(SortedTokens + m)
        amax = tl.load(AGlobals + source)
        for pn in tl.range(N // TILE):
            n = pn * TILE + col
            gate = _compact_gemv(
                tl.broadcast_to(WGate, (TILE,)), ACodes, AScales, source, n, n < N, N, K, TILE, 16,
            )
            up = _compact_gemv(
                tl.broadcast_to(WUp, (TILE,)), ACodes, AScales, source, n, n < N, N, K, TILE, 16,
            )
            gate *= amax * gs_gate
            up *= amax * gs_up
            act = ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16)
            tl.store(scratch + n, act)
        tl.debug_barrier()
        row = tl.full((1,), 0, tl.int32) + m
        activation = tl.load(scratch + tl.arange(0, N)).to(tl.float32)
        quantize_activation_tile(activation[None, :], ActCodes, ActScales, ActGlobals, row, row < end, N, 1)
        tl.debug_barrier()


@triton.jit
def _compact_fp4_columns(columns):
    # Interleave the two group-16 tiles across the two N warps. Each
    # warp owns both SwiGLU operands for every column in one FP4 group.
    return (columns // 8 % 2) * 16 + (columns // 16 % 2) * 8 + columns % 8


@triton.jit
def _compact_split_projections(value, BM: tl.constexpr, BN: tl.constexpr):
    return tl.split(value.reshape(BM, 2, 2, 2, 8).permute(0, 3, 2, 4, 1).reshape(BM, BN, 2))


@triton.jit
def _gate_up_mma_tile(
    w_gate, w_up, gs_gate, gs_up, ACodes, AScales, AGlobals, source, live, pn,
    N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr,
    UNMASKED_N: tl.constexpr = False, REGISTER_GROUPS: tl.constexpr = False,
):
    col = tl.arange(0, 2 * BN)
    n = pn * BN + (_compact_fp4_columns(col) if REGISTER_GROUPS else col % BN)
    pair_bank = tl.where(col < BN, w_gate, w_up)
    if UNMASKED_N:
        # Compact expert-bank components start on cache-line boundaries.
        pair_bank = tl.multiple_of(pair_bank, 16)
    acc = tl.zeros((BM, 2 * BN), tl.float32)
    if REGISTER_GROUPS:
        acc = tle.gpu.set_layout(acc, tle.gpu.MmaEncoding([2, 0], [2, 2], [16, 8]))
    for k_step in tl.range(0, K // BK, num_stages=STAGES):
        kk = k_step * (BK // 2) + tl.arange(0, BK // 2)
        gg = k_step * (BK // 16) + tl.arange(0, BK // 16)
        mask_n = None if UNMASKED_N else n < N
        packed, wscales = _weight_tile(pair_bank[:, None], n, kk, gg, mask_n, N, K, "evict_first")
        a_row = ACodes + source.to(tl.int64) * (K // 2)
        sa_row = AScales + source.to(tl.int64) * (K // 16)
        if UNMASKED_N:
            a_row = tl.multiple_of(a_row, 16)
            sa_row = tl.multiple_of(sa_row, 16)
        a = tl.load(a_row[:, None] + kk[None, :], live[:, None], 0)
        sa = tl.load(sa_row[:, None] + gg[None, :], live[:, None], 0)
        acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", packed, wscales, "e2m1", acc)
    amax = tl.load(AGlobals + source, live, 0.0)
    if REGISTER_GROUPS:
        layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [2, 2], [16, 8])
        row_scale = tle.gpu.set_layout(amax, tle.gpu.SlicedEncoding(1, layout))
        weight_scale = tle.gpu.set_layout(tl.where(col < BN, gs_gate, gs_up), tle.gpu.SlicedEncoding(0, layout))
        scaled = tle.gpu.set_layout(acc * (row_scale[:, None] * weight_scale[None, :]), layout)
        gate, up = _compact_split_projections(scaled, BM, BN)
    else:
        gate, up = tl.split(acc.reshape(BM, 2, BN).permute(0, 2, 1))
        gate *= amax[:, None] * gs_gate
        up *= amax[:, None] * gs_up
    return ((gate * tl.sigmoid(gate)) * up).to(tl.bfloat16)


@triton.jit
def compact_gate_up_swiglu_fp4(
    Offsets, SortedTokens, ExpertBases, UniqueCount,
    ACodes, AScales, AGlobals, ActOut,
    GATE_OFF: tl.constexpr, UP_OFF: tl.constexpr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr = 16, BN: tl.constexpr = 32, BK: tl.constexpr = 256, STAGES: tl.constexpr = 3,
    TIER: tl.constexpr = 0, PDL: tl.constexpr = True,
    ActScales=None, ActGlobals=None, tokens=16, FORCE_MMA: tl.constexpr = False, WARPS: tl.constexpr = 4,
    ACT_PRE_SCALE: tl.constexpr = 0.0,
):
    """Fuse SwiGLU and rowwise FP4 quantization using CTA-local tiles."""
    if PDL:
        pdl.wait()
    count = tl.load(UniqueCount + TIER)
    if count == 0:
        if PDL:
            pdl.launch_dependents()
        return
    list_base: tl.constexpr = 129 if TIER == 0 else 257
    FUSED: tl.constexpr = ActScales is not None and ACT_PRE_SCALE == 0.0
    tiles_n: tl.constexpr = 1 if FUSED else triton.cdiv(N, BN)
    if FUSED:
        tl.static_assert(N % BN == 0)
        scratch = tle.gpu.alloc((BM * N,), tl.bfloat16, nv_mma_shared_layout=False)
        scratch_ptr = tle.gpu.local_ptr(scratch, (0,))
    total = count * tiles_n
    stride = tl.num_programs(0)
    row = tl.arange(0, BM)
    col = tl.arange(0, BN)
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS], [16, 8])
    register_groups: tl.constexpr = ACT_PRE_SCALE != 0.0 and BM == 16 and BN == 32 and WARPS == 4 and N % BN == 0
    for task in tl.range(tl.program_id(0), total, stride):
        group = tl.load(Offsets + list_base + task // tiles_n)
        start = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        bank = tl.load(ExpertBases + group).to(tl.pointer_type(tl.uint8))
        w_gate = bank + GATE_OFF
        w_up = bank + UP_OFF
        if FUSED and not FORCE_MMA and tokens <= 2:
            _gate_up_gemv(
                w_gate, w_up, ACodes, AScales, AGlobals, SortedTokens, start, end,
                ActOut, ActScales, ActGlobals, scratch_ptr, N, K, WARPS,
            )
        else:
            m = start + row
            live = m < end
            source = tl.load(SortedTokens + m, live, 0)
            gs_gate = tl.load((w_gate + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            gs_up = tl.load((w_up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
            if FUSED:
                for pn in tl.range(N // BN):
                    rounded = _gate_up_mma_tile(
                        w_gate, w_up, gs_gate, gs_up, ACodes, AScales, AGlobals, source, live, pn,
                        N, K, BM, BN, BK, STAGES,
                    )
                    address = scratch_ptr + row[:, None] * N + pn * BN + col[None, :]
                    tl.store(tle.gpu.set_layout(address, layout), rounded)
                tl.debug_barrier()
                for begin in tl.range(0, end - start, 4):
                    tile_rows = begin + tl.arange(0, 4)
                    active = start + tile_rows < end
                    address = scratch_ptr + tile_rows[:, None] * N + tl.arange(0, N)[None, :]
                    activation = tl.load(address, active[:, None], 0.0).to(tl.float32)
                    quantize_activation_tile(
                        activation, ActOut, ActScales, ActGlobals, start + tile_rows, active, N, 4,
                    )
                tl.debug_barrier()
            else:
                pn = task % tiles_n
                rounded = _gate_up_mma_tile(
                    w_gate, w_up, gs_gate, gs_up, ACodes, AScales, AGlobals, source, live, pn,
                    N, K, BM, BN, BK, STAGES, ACT_PRE_SCALE != 0.0 and N % BN == 0, register_groups,
                )
                if ACT_PRE_SCALE != 0.0:
                    _store_compact_activation(
                        rounded, ActOut, ActScales, m, live, pn, N, BM, BN, ACT_PRE_SCALE, register_groups,
                    )
                else:
                    n = pn * BN + col
                    dst = tle.gpu.set_layout(ActOut + m[:, None].to(tl.int64) * N + n[None, :], layout)
                    tl.store(dst, rounded, live[:, None] & (n[None, :] < N))
        if PDL and task + stride >= total:
            pdl.launch_dependents()


@triton.jit
def _store_compact_activation(
    rounded, Codes, Scales, row, live, pn,
    N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, ACT_PRE_SCALE: tl.constexpr,
    REGISTER_GROUPS: tl.constexpr,
):
    tl.static_assert(N % 16 == 0 and BN % 16 == 0)
    packed, scale = pack_prescaled_activation(rounded, BM, BN, ACT_PRE_SCALE)
    r64 = row[:, None].to(tl.int64)
    if REGISTER_GROUPS:
        layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [2, 2], [16, 8])
        rr = tle.gpu.set_layout(row.to(tl.int64), tle.gpu.SlicedEncoding(1, layout))
        cols = tle.gpu.set_layout(tl.arange(0, 2 * BN), tle.gpu.SlicedEncoding(0, layout))
        n = pn * BN + _compact_fp4_columns(cols)
        dst, _ = _compact_split_projections(rr[:, None] * (N // 2) + n[None, :] // 2, BM, BN)
        dst_pairs, _ = tl.split(dst.reshape(BM, BN // 2, 2))
        scale_dst, _ = _compact_split_projections(rr[:, None] * (N // 16) + n[None, :] // 16, BM, BN)
        scale_groups = tl.min(scale_dst.reshape(BM, BN // 16, 16), 2)
        active = tle.gpu.set_layout(live, tle.gpu.SlicedEncoding(1, layout))
        tl.store(Codes + dst_pairs, packed, active[:, None])
        tl.store(Scales + scale_groups, scale, active[:, None])
    else:
        pair = pn * (BN // 2) + tl.arange(0, BN // 2)
        group = pn * (BN // 16) + tl.arange(0, BN // 16)
        tl.store(Codes + r64 * (N // 2) + pair[None, :], packed, live[:, None] & (pair[None, :] < N // 2))
        tl.store(
            Scales + r64 * (N // 16) + group[None, :],
            scale, live[:, None] & (group[None, :] < N // 16),
        )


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
    TIER: tl.constexpr = 0, PDL: tl.constexpr = True, tokens=16, WARPS: tl.constexpr = 4,
    ACT_PRE_SCALE: tl.constexpr = 0.0,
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
    layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS], [16, 8])
    for task in tl.range(base_tid, total, stride):
        rank = task // tiles_n
        pn = task % tiles_n
        group = tl.load(Offsets + list_base + rank)
        start = tl.load(Offsets + group)
        end = tl.load(Offsets + group + 1)
        bank = tl.load(ExpertBases + group).to(tl.pointer_type(tl.uint8))
        w_down = bank + DOWN_OFF
        if ACT_PRE_SCALE != 0.0:
            w_down = tl.multiple_of(w_down, 16)
        n = pn * BN + tl.arange(0, BN)
        valid_n = n < N
        mask_n = None if ACT_PRE_SCALE != 0.0 and N % BN == 0 else valid_n
        m = start + tl.arange(0, BM)
        m_ok = m < end
        # Routed groups are nonempty. Padding rows can reuse the first valid
        # activation without affecting a live row or reading beyond the arena.
        a_row = tl.where(m_ok, m, start).to(tl.int64)
        a_base = ActCodes + a_row * (K // 2)
        sa_base = ActScales + a_row * (K // 16)
        if ACT_PRE_SCALE != 0.0:
            a_base = tl.multiple_of(a_base, 16)
            sa_base = tl.multiple_of(sa_base, 16)
        acc = tl.zeros((BM, BN), tl.float32)
        for k_step in tl.range(0, K // BK, num_stages=STAGES):
            kk = k_step * (BK // 2) + tl.arange(0, BK // 2)
            gg = k_step * (BK // 16) + tl.arange(0, BK // 16)
            w, sw = _weight_tile(w_down, n, kk, gg, mask_n, N, K, "evict_first")
            a = tl.load(a_base[:, None] + kk[None, :])
            sa = tl.load(sa_base[:, None] + gg[None, :]).to(tl.float8e4nv, bitcast=True)
            acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
        wscale = tl.load((w_down + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        if ACT_PRE_SCALE != 0.0:
            result = acc * (wscale * (1.0 / ACT_PRE_SCALE))
        else:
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
    ROUTE_CAP: tl.constexpr = 128, PDL: tl.constexpr = True, ROWS: tl.constexpr = 4,
):
    """Fused route sort/tier split (CTA 0) and FP4 activation quantization (CTAs 1..N)."""
    pid = tl.program_id(0)
    if pid == 0:
        if ROWS == 1 and tokens * TOP_K <= 32:
            compact_route_plan(
                Ids, Slots, Resident, Stage, Cold, Offsets, SortedTokens, SortedRoutes,
                ExpertBases, UniqueCount, tokens, TOP_K, SLOT_BYTES, 32, PDL,
            )
        else:
            compact_route_plan(
                Ids, Slots, Resident, Stage, Cold, Offsets, SortedTokens, SortedRoutes,
                ExpertBases, UniqueCount, tokens, TOP_K, SLOT_BYTES, ROUTE_CAP, PDL,
            )
    else:
        if PDL:
            pdl.wait()
            pdl.launch_dependents()
        total_tiles = tl.cdiv(tokens, ROWS)
        col = tl.arange(0, K)
        r_idx = tl.arange(0, ROWS)
        for tile in tl.range(pid - 1, total_tiles, tl.num_programs(0) - 1):
            row = tile * ROWS + r_idx
            active = row < tokens
            x = tl.load(X + row[:, None].to(tl.int64) * x_stride + col[None, :], active[:, None], 0.0).to(tl.float32)
            quantize_activation_tile(x, ACodes, AScales, AGlobals, row, active, K, ROWS)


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
    Residual=None, residual_stride=0, PROJECT_GATE: tl.constexpr = False, WARPS: tl.constexpr = 4,
    DOWN_WARPS: tl.constexpr = 4, DOWN_BM: tl.constexpr = 16, DOWN_BN: tl.constexpr = 64,
    DOWN_BK: tl.constexpr = 256, DOWN_STAGES: tl.constexpr = 2, QUANT_ROWS: tl.constexpr = 4,
    ACT_PRE_SCALE: tl.constexpr = 0.0,
):
    """Unified multi-phase dispatcher for SM120 compact M<=16 W4A4 FP4 routed MoE with resident/cold split."""
    if PHASE == 0:
        compact_route_plan_and_quant_x(
            X, Ids, Slots, Resident, Stage, Cold,
            Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
            ACodes, AScales, AGlobals,
            tokens, x_stride, TOP_K, K, SLOT_BYTES, 128, PDL, 1 if ACT_PRE_SCALE != 0.0 else 4,
        )
    elif PHASE == 1:
        quantize_rows_fp4(X, ACodes, AScales, AGlobals, tokens, x_stride, K, 4)
    elif PHASE == 2 or PHASE == 5:
        tier: tl.constexpr = 0 if PHASE == 2 else 1
        compact_gate_up_swiglu_fp4(
            Offsets, SortedTok, ExpertBases, UniqueCount, ACodes, AScales, AGlobals,
            ActCodes if ACT_PRE_SCALE != 0.0 else ActBf16,
            GATE_OFF, UP_OFF, INTER, K, BM, BN, BK, STAGES, tier, PDL,
            ActScales if ACT_PRE_SCALE != 0.0 else None, None, tokens, True, WARPS, ACT_PRE_SCALE,
        )
    elif PHASE == 3 or PHASE == 6:
        tier: tl.constexpr = 0 if PHASE == 3 else 1
        compact_quantize_act_fp4(
            Offsets, UniqueCount, ActBf16, ActCodes, ActScales, ActGlobals, INTER, QUANT_ROWS, tier, PDL,
        )
    elif PHASE == 4 or PHASE == 7:
        tier: tl.constexpr = 0 if PHASE == 4 else 1
        compact_down_fp4(
            Offsets, SortedTok, SortedRoute, ExpertBases, UniqueCount,
            ActCodes, ActScales, ActGlobals, Parts, DOWN_OFF, TOP_K, K, INTER,
            DOWN_BM, DOWN_BN, DOWN_BK, DOWN_STAGES, tier, PDL, tokens, DOWN_WARPS, ACT_PRE_SCALE,
        )
    else:
        combine_routes_fp32(
            Parts, Scores, Output, tokens, out_stride, TOP_K, K, 256, OUT_DTYPE,
            SharedOut, SharedGate, shared_stride, shared_gate_stride, HAS_SHARED, PDL,
            Residual=Residual, residual_stride=residual_stride,
            GateInput=X, x_stride=x_stride, PROJECT_GATE=PROJECT_GATE,
        )
