# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 grouped NVFP4 kernels over the ModelOpt expert-bank ABI."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def count_routes(Ids, Counts, T, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                 EXPERT_TILE: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    active = i < T * TOP_K
    expert = tl.load(Ids + i, active, 0)
    counts = tl.histogram(expert, EXPERT_TILE, mask=active)
    e = tl.arange(0, EXPERT_TILE)
    tl.store(Counts + e * BLOCKS + block, counts, e < EXPERTS)


@triton.jit
def prefix_routes(Counts, Offsets, BlockOffsets, T, TOP_K: tl.constexpr, EXPERTS: tl.constexpr,
                  EXPERT_TILE: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
                  SCAN_BLOCKS: tl.constexpr):
    experts = tl.arange(0, EXPERT_TILE)
    blocks = tl.arange(0, SCAN_BLOCKS)
    positions = experts[:, None] * BLOCKS + blocks[None, :]
    valid = (experts[:, None] < EXPERTS) & (blocks[None, :] < tl.cdiv(T * TOP_K, BLOCK))
    counts = tl.load(Counts + positions, valid, 0)
    ends = tl.cumsum(tl.sum(counts, 1))
    starts = ends - tl.sum(counts, 1)
    tl.store(Offsets + experts, starts, experts < EXPERTS)
    tl.store(Offsets + EXPERTS, tl.sum(tl.sum(counts, 1), 0))
    tl.store(BlockOffsets + positions, starts[:, None] + tl.cumsum(counts, 1) - counts, valid)


@triton.jit
def scatter_routes(Ids, Counts, BlockOffsets, SortedTokens, SortedRoutes, T,
                   TOP_K: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr):
    block, expert = tl.program_id(0), tl.program_id(1)
    cell = expert * BLOCKS + block
    if tl.load(Counts + cell) != 0:
        i = block * BLOCK + tl.arange(0, BLOCK)
        active = (i < T * TOP_K) & (tl.load(Ids + i, i < T * TOP_K, -1) == expert)
        destination = tl.load(BlockOffsets + cell) + tl.cumsum(active.to(tl.int32)) - 1
        tl.store(SortedTokens + destination, i // TOP_K, active)
        tl.store(SortedRoutes + destination, i % TOP_K, active)


@triton.jit
def quantize_rows(X, Codes, Scales, Globals, WIDTH: tl.constexpr, PLANES: tl.constexpr = 1):
    """Encode the activation and its residuals as additive NVFP4 planes."""
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    x = tl.load(X + row * WIDTH + col)
    for plane in tl.static_range(PLANES):
        global_scale = tl.maximum(tl.div_rn(tl.max(tl.abs(x), 0), 2688.0), 1e-12)
        maximum = tl.max(tl.reshape(tl.abs(x), (WIDTH // 16, 16)), 1)
        scale = tl.div_rn(maximum, 6.0 * global_scale).to(tl.float8e4nv)
        denom = scale.to(tl.float32) * global_scale
        inv = tl.where(denom > 0, tl.div_rn(1.0, denom), 0.0)
        pairs = tl.reshape(tl.reshape(x, (WIDTH // 16, 16)) * inv[:, None], (WIDTH // 2, 2))
        lo, hi = tl.split(pairs)
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 q; cvt.rn.satfinite.e2m1x2.f32 q, $2, $1; mov.b32 $0, {q,q,q,q}; }",
            "=r,f,f", [lo, hi], dtype=tl.uint32, is_pure=True, pack=1,
        ).to(tl.uint8)
        slot = row * PLANES + plane
        tl.store(Codes + slot * (WIDTH // 2) + tl.arange(0, WIDTH // 2), packed)
        tl.store(Scales + slot * (WIDTH // 16) + tl.arange(0, WIDTH // 16),
                 scale.to(tl.uint8, bitcast=True))
        tl.store(Globals + slot, global_scale)
        if plane + 1 < PLANES:
            code = tl.interleave(packed & 15, packed >> 4)
            magnitude = code & 7
            decoded = tl.where(magnitude < 4, magnitude.to(tl.float32) * 0.5,
                               tl.where(magnitude < 7, magnitude.to(tl.float32) - 2.0, 6.0))
            decoded = tl.where((code & 8) != 0, -decoded, decoded)
            residual = tl.reshape(decoded, (WIDTH // 16, 16)) * denom[:, None]
            x -= residual.reshape(WIDTH)


@triton.jit
def _weight_tile(Bank, n, kk, gg, valid_n, N: tl.constexpr, K: tl.constexpr):
    packed = tl.load(Bank + n[None, :] * (K // 2) + kk[:, None], valid_n[None, :], 0)
    scales = tl.load(Bank + N * (K // 2) + n[:, None] * (K // 16) + gg[None, :], valid_n[:, None], 0)
    return packed, scales.to(tl.float8e4nv, bitcast=True)


@triton.jit
def grouped_project(Resident, Cold, Layers, ExpertOffsets, Offsets, SortedTokens, SortedRoutes,
                    Codes, Scales, Globals, Output, Layer,
                    EXPERTS: tl.constexpr, TOP_K: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                    GATE_UP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                    PLANES: tl.constexpr = 1):
    expert = tl.program_id(1)
    start = tl.load(Offsets + expert)
    end = tl.load(Offsets + expert + 1)
    if start < end:
        layer = Layers + Layer * 18
        index = ExpertOffsets + 2 * (Layer * EXPERTS + expert)
        resident = tl.load(index)
        bank = tl.where(resident >= 0, Resident + tl.load(layer + 2) + resident,
                        Cold + tl.load(layer + 4) + tl.load(index + 1))
        weight = bank + tl.load(layer + (6 if GATE_UP else 14))
        wscale = tl.load((weight + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))
        if GATE_UP:
            up = bank + tl.load(layer + 10)
            uscale = tl.load((up + N * (K // 2 + K // 16)).to(tl.pointer_type(tl.float32)))

        n = tl.program_id(0) * BN + tl.arange(0, BN)
        valid_n = n < N
        for begin in range(start, end, BM):
            m = begin + tl.arange(0, BM)
            source = tl.load(SortedTokens + m, m < end, 0) if GATE_UP else m
            accumulators = ()
            up_accumulators = ()
            for _plane in tl.static_range(PLANES):
                accumulators += (tl.zeros((BM, BN), tl.float32),)
                if GATE_UP:
                    up_accumulators += (tl.zeros((BM, BN), tl.float32),)
            for k in tl.range(0, K // BK, num_stages=2):
                kk = k * (BK // 2) + tl.arange(0, BK // 2)
                gg = k * (BK // 16) + tl.arange(0, BK // 16)
                w, sw = _weight_tile(weight, n, kk, gg, valid_n, N, K)
                if GATE_UP:
                    u, su = _weight_tile(up, n, kk, gg, valid_n, N, K)
                for plane in tl.static_range(PLANES):
                    slot = source * PLANES + plane
                    a = tl.load(Codes + slot[:, None] * (K // 2) + kk[None, :], m[:, None] < end, 0)
                    sa = tl.load(Scales + slot[:, None] * (K // 16) + gg[None, :], m[:, None] < end, 0)
                    sa = sa.to(tl.float8e4nv, bitcast=True)
                    dot = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", accumulators[plane])
                    accumulators = accumulators[:plane] + (dot,) + accumulators[plane + 1:]
                    if GATE_UP:
                        dot_up = tl.dot_scaled(a, sa, "e2m1", u, su, "e2m1", up_accumulators[plane])
                        up_accumulators = up_accumulators[:plane] + (dot_up,) + up_accumulators[plane + 1:]
            result = tl.zeros((BM, BN), tl.float32)
            if GATE_UP:
                up_result = tl.zeros((BM, BN), tl.float32)
            for plane in tl.static_range(PLANES):
                amax = tl.load(Globals + source * PLANES + plane, m < end, 0)
                result += accumulators[plane] * (amax[:, None] * wscale)
                if GATE_UP:
                    up_result += up_accumulators[plane] * (amax[:, None] * uscale)
            if GATE_UP:
                destination = m
                result = (result / (1.0 + tl.exp(-result))) * up_result
            else:
                token = tl.load(SortedTokens + m, m < end, 0)
                route = tl.load(SortedRoutes + m, m < end, 0)
                destination = token * TOP_K + route
            layout: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, 4], [16, 8])
            output = tle.gpu.set_layout(Output + destination[:, None] * N + n[None, :], layout)
            tl.store(output, result, (m[:, None] < end) & valid_n[None, :])


@triton.jit
def combine_routes(Parts, Scores, Output, TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    for route in tl.static_range(TOP_K):
        pair = token * TOP_K + route
        result = result + tl.load(Scores + pair) * tl.load(Parts + pair * WIDTH + col, col < WIDTH, 0)
    tl.store(Output + token * WIDTH + col, result, col < WIDTH)
