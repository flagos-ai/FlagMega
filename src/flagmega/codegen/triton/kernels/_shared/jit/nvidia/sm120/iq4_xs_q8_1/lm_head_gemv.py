# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-row IQ4_XS by Q8_1 language model head."""

import triton
import triton.experimental.tle.language.gpu as gpu
import triton.language as tl

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.glu_wpr import (
    _half_scale,
    _reduce_glu,
    _warp_lanes,
)


@triton.jit
def _weight_pair_m(ptr, active, CACHE_MODE: tl.constexpr):
    # IQ4_XS has 136-byte super-blocks, so headers and code pairs stay 8-byte aligned.
    if CACHE_MODE == 4 and active is None:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.v2.u32 {$0,$1},[$2];",
            constraints="=r,=r,l", args=[ptr], dtype=(tl.uint32, tl.uint32),
            is_pure=True, pack=1,
        )
    elif CACHE_MODE == 4:
        return tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.u32 p, $3, 0; mov.u32 $0, 0; mov.u32 $1, 0;"
            " @p ld.global.nc.L1::no_allocate.v2.u32 {$0,$1},[$2]; }",
            constraints="=r,=r,l,r", args=[ptr, active.to(tl.uint32)],
            dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
        )
    elif active is None and CACHE_MODE >= 2:
        POLICY: tl.constexpr = "evict_first" if CACHE_MODE == 2 else "no_allocate"
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::" + POLICY + ".L2::256B.v2.u32 {$0,$1},[$2];",
            constraints="=r,=r,l", args=[ptr], dtype=(tl.uint32, tl.uint32),
            is_pure=True, pack=1,
        )
    CACHE: tl.constexpr = ".cg" if (CACHE_MODE == 1 or CACHE_MODE == 3) else ""
    EVICT: tl.constexpr = "evict_first" if CACHE == "" else ""
    word = tl.load(ptr, active, 0 if active is not None else None,
                   cache_modifier=CACHE, eviction_policy=EVICT)
    return word.to(tl.uint32), (word >> 32).to(tl.uint32)


@triton.jit
def _iq4_scale_m(lo, hi, group):
    return (((hi >> (4 * group)) & 15) |
            (((lo >> (16 + 2 * group)) & 3) << 4)).to(tl.int32) - 32


@triton.jit
def _store_logit_m(ptr, value, active, STREAM_STORE: tl.constexpr):
    if STREAM_STORE:
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.u32 p, $3, 0; @p st.global.cs.f32 [$1], $2; mov.u32 $0, 0; }",
            constraints="=r,l,f,r", args=[ptr.to(tl.uint64), value, active.to(tl.uint32)],
            dtype=tl.uint32, is_pure=False, pack=1,
        )
    else:
        tl.store(ptr, value, active)


@triton.constexpr_function
def warp_row_layout(NUM_WARPS):
    return gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])

@triton.jit
def iq4_dp4a_step(word, q0, q1, acc, t0, t1, t2, t3):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel, idx, m, lo, hi, p0, p1, a, b;
        shr.u32 idx, $1, 16;
        and.b32 sel, $1, 0x88888888;
        shr.u32 sel, sel, 1;
        or.b32 sel, sel, 0x32103210;
        and.b32 m, $1, 0x7777;
        prmt.b32 lo, $5, $6, m;
        prmt.b32 hi, $7, $8, m;
        prmt.b32 p0, lo, hi, sel;
        shr.u32 sel, sel, 16;
        and.b32 m, idx, 0x7777;
        prmt.b32 lo, $5, $6, m;
        prmt.b32 hi, $7, $8, m;
        prmt.b32 p1, lo, hi, sel;
        prmt.b32 a, p0, p1, 0x6420;
        prmt.b32 b, p0, p1, 0x7531;
        dp4a.s32.s32 a, a, $2, $4;
        dp4a.s32.s32 $0, b, $3, a;
        }""",
        constraints="=r,r,r,r,r,r,r,r,r", args=[word, q0, q1, acc, t0, t1, t2, t3],
        dtype=tl.int32, is_pure=True, pack=1,
    )

@triton.jit
def warp_reduce_step(x, offset):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 peer;
        shfl.sync.bfly.b32 peer, $1, $2, 0x1f, 0xffffffff;
        add.rn.f32 $0, $1, peer;
        }""",
        constraints="=f,f,r", args=[x, offset], dtype=tl.float32, is_pure=False, pack=1,
    )

@triton.jit
def _load_weights_m1(WP, row, k_block, codes_offset, N: tl.constexpr, K: tl.constexpr,
                     MASK_WEIGHTS: tl.constexpr, CACHE_MOD: tl.constexpr):
    base = WP + row * ((K // 256) * 17) + k_block * 17
    active = row < N if MASK_WEIGHTS else None
    CACHE_MODE: tl.constexpr = 4 if CACHE_MOD == "no_allocate" else (1 if CACHE_MOD == ".cg" else 0)
    h, s = _weight_pair_m(base, active, CACHE_MODE)
    w0, w1 = _weight_pair_m(base + codes_offset, active, CACHE_MODE)
    w2, w3 = _weight_pair_m(base + codes_offset + 1, active, CACHE_MODE)
    return h, s, (w0, w1, w2, w3)

@triton.jit
def _load_q8_m1(QP, lane, it):
    q = QP + (lane + 32 * it) * 9
    dx = _half_scale(tl.load(q, eviction_policy="evict_last"))
    q0, q1 = (), ()
    for j in tl.static_range(4):
        q0 += (tl.load(q + 1 + j, eviction_policy="evict_last"),)
        q1 += (tl.load(q + 5 + j, eviction_policy="evict_last"),)
    return dx, q0, q1

@triton.jit
def _accumulate_m1(weight, dx, q0, q1, acc, group, NUM_WARPS: tl.constexpr):
    E: tl.constexpr = warp_row_layout(NUM_WARPS)
    h, s, words = weight
    sg = _iq4_scale_m(h, s, group)
    dw = _half_scale(h)
    t0 = tl.full((), 0xbfad9881, tl.uint32)
    t1 = tl.full((), 0xf6eaddcf, tl.uint32)
    t2 = tl.full((), 0x26190d01, tl.uint32)
    t3 = tl.full((), 0x71594535, tl.uint32)
    dot = gpu.set_layout(tl.full((NUM_WARPS, 32), 0, tl.int32), E)
    for j in tl.static_range(4):
        dot = iq4_dp4a_step(words[j], q0[j], q1[j], dot, t0, t1, t2, t3)
    d = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f", args=[dw, dx],
        dtype=tl.float32, is_pure=True, pack=1,
    )
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", constraints="=f,f,f,f",
        args=[d, (dot * sg).to(tl.float32), acc],
        dtype=tl.float32, is_pure=True, pack=1,
    )

@triton.jit
def _step_m1(QP, WP, it, lane, row_base, acc, N: tl.constexpr, K: tl.constexpr,
             NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
             LOAD_BATCH: tl.constexpr, MASK_WEIGHTS: tl.constexpr, CACHE_MOD: tl.constexpr):
    dx, q0, q1 = _load_q8_m1(QP, lane, it)
    group = lane % 8
    k_block = lane // 8 + 4 * it
    next_acc = ()
    for batch in tl.static_range(ROWS_PER_WARP // LOAD_BATCH):
        weights = ()
        for r in tl.static_range(LOAD_BATCH):
            row = row_base + batch * LOAD_BATCH + r
            weights += (_load_weights_m1(WP, row, k_block, 1 + 2 * group,
                                         N, K, MASK_WEIGHTS, CACHE_MOD),)
        for r in tl.static_range(LOAD_BATCH):
            value = _accumulate_m1(weights[r], dx, q0, q1, acc[batch * LOAD_BATCH + r],
                                   group, NUM_WARPS)
            next_acc += (value,)
    return next_acc

@triton.jit
def _pipeline_m1(QP, WP, lane, row_base, acc, N: tl.constexpr, K: tl.constexpr,
                 NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                 LOAD_BATCH: tl.constexpr, MASK_WEIGHTS: tl.constexpr, CACHE_MOD: tl.constexpr):
    group = lane % 8
    k_lane = lane // 8
    codes_offset = 1 + 2 * group
    weights = ()
    for r in tl.static_range(ROWS_PER_WARP):
        weights += (_load_weights_m1(WP, row_base + r, k_lane, codes_offset,
                                     N, K, MASK_WEIGHTS, CACHE_MOD),)
    for it in tl.range(K // 1024 - 1, loop_unroll_factor=1):
        dx, q0, q1 = _load_q8_m1(QP, lane, it)
        next_weights, next_acc = (), ()
        for batch in tl.static_range(ROWS_PER_WARP // LOAD_BATCH):
            for r in tl.static_range(LOAD_BATCH):
                row = row_base + batch * LOAD_BATCH + r
                next_weights += (_load_weights_m1(WP, row, k_lane + 4 * (it + 1), codes_offset,
                                                  N, K, MASK_WEIGHTS, CACHE_MOD),)
            for r in tl.static_range(LOAD_BATCH):
                value = _accumulate_m1(weights[batch * LOAD_BATCH + r], dx, q0, q1,
                                       acc[batch * LOAD_BATCH + r], group, NUM_WARPS)
                next_acc += (value,)
        weights, acc = next_weights, next_acc

    dx, q0, q1 = _load_q8_m1(QP, lane, K // 1024 - 1)
    final = ()
    for r in tl.static_range(ROWS_PER_WARP):
        final += (_accumulate_m1(weights[r], dx, q0, q1, acc[r], group, NUM_WARPS),)
    return final

@triton.jit
def _warp_row_tile(Q, W, Y, tile_id, N: tl.constexpr, K: tl.constexpr,
                   NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                   LOAD_BATCH: tl.constexpr, MASK_WEIGHTS: tl.constexpr,
                   CACHE_MOD: tl.constexpr, STREAM_STORE: tl.constexpr, LOOP_MODE: tl.constexpr):
    E: tl.constexpr = warp_row_layout(NUM_WARPS)
    SHAPE: tl.constexpr = (NUM_WARPS, 32)
    warp, lane = _warp_lanes(NUM_WARPS, E)
    row_base = (tile_id * NUM_WARPS + warp) * ROWS_PER_WARP
    QP = Q.to(tl.pointer_type(tl.uint32))
    WP = W.to(tl.pointer_type(tl.uint64))
    zero = gpu.set_layout(tl.full(SHAPE, 0., tl.float32), E)
    acc = ()
    for _r in tl.static_range(ROWS_PER_WARP):
        acc += (zero,)

    if LOOP_MODE == 0:
        for it in tl.static_range(K // 1024):
            acc = _step_m1(QP, WP, it, lane, row_base, acc, N, K, NUM_WARPS,
                           ROWS_PER_WARP, LOAD_BATCH, MASK_WEIGHTS, CACHE_MOD)
    elif LOOP_MODE == 1:
        for it in tl.range(K // 1024, loop_unroll_factor=1):
            acc = _step_m1(QP, WP, it, lane, row_base, acc, N, K, NUM_WARPS,
                           ROWS_PER_WARP, LOAD_BATCH, MASK_WEIGHTS, CACHE_MOD)
    else:
        acc = _pipeline_m1(QP, WP, lane, row_base, acc, N, K, NUM_WARPS,
                           ROWS_PER_WARP, LOAD_BATCH, MASK_WEIGHTS, CACHE_MOD)

    if ROWS_PER_WARP == 1:
        output = acc[0]
        for stage in tl.static_range(5):
            output = warp_reduce_step(output, 16 >> stage)
    else:
        reduced = ()
        for r in tl.static_range(0, ROWS_PER_WARP, 2):
            a, b = _reduce_glu(acc[r], acc[r + 1])
            reduced += (a, b)
        output = reduced[0]
        for r in tl.static_range(1, ROWS_PER_WARP):
            output = tl.where(lane == r, reduced[r], output)
    index = row_base + lane
    _store_logit_m(Y + index, output, (lane < ROWS_PER_WARP) & (index < N), STREAM_STORE)

@triton.jit
def iq4_q8_lm_head_warp_row(Q, W, U, Y, Z, N: tl.constexpr, K: tl.constexpr,
                            MODE: tl.constexpr, ROWS: tl.constexpr = 1,
                            NUM_WARPS: tl.constexpr = 4, ROWS_PER_WARP: tl.constexpr = 4,
                            LOAD_BATCH: tl.constexpr = 1, GRID_CTAS: tl.constexpr = 0,
                            CACHE_MOD: tl.constexpr = '', STREAM_STORE: tl.constexpr = 0,
                            LOOP_MODE: tl.constexpr = 0):
    tl.static_assert(ROWS == 1 and MODE == 0)
    tl.static_assert(K % 1024 == 0 and N * (K // 256) * 136 < 2147483648)
    tl.static_assert(NUM_WARPS == 4 or NUM_WARPS == 8)
    tl.static_assert(ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4 or ROWS_PER_WARP == 8)
    tl.static_assert((LOAD_BATCH == 1 or LOAD_BATCH == 2) and ROWS_PER_WARP % LOAD_BATCH == 0)
    tl.static_assert(CACHE_MOD == '' or CACHE_MOD == '.cg' or CACHE_MOD == 'no_allocate')
    tl.static_assert(LOOP_MODE >= 0 and LOOP_MODE <= 2)
    tl.static_assert(STREAM_STORE == 0 or STREAM_STORE == 1)
    TILE: tl.constexpr = NUM_WARPS * ROWS_PER_WARP
    pid = tl.program_id(0)
    if GRID_CTAS == 0:
        _warp_row_tile(Q, W, Y, pid, N, K, NUM_WARPS, ROWS_PER_WARP,
                       LOAD_BATCH, N % TILE != 0, CACHE_MOD, STREAM_STORE, LOOP_MODE)
    else:
        for step in range(tl.cdiv(N, GRID_CTAS * TILE)):
            tile = pid + step * GRID_CTAS
            _warp_row_tile(Q, W, Y, tile, N, K, NUM_WARPS, ROWS_PER_WARP,
                           LOAD_BATCH, N % (GRID_CTAS * TILE) != 0, CACHE_MOD, STREAM_STORE, LOOP_MODE)
