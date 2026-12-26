# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Warp-local IQ4_XS x Q8_1 projection for a single token."""

import triton
import triton.experimental.tle.language.gpu as gpu
import triton.language as tl

from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.glu_wpr import (
    _half_scale,
    _packets_m,
    _reduce_glu,
    _warp_lanes,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _accumulate_m1 as _accumulate_m1,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _iq4_scale_m as _iq4_scale_m,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import _load_q8_m1 as _load_q8_m1
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _load_weights_m1 as _load_weights_m1,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _pipeline_m1 as _pipeline_m1,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import _step_m1 as _step_m1
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _store_logit_m as _store_logit_m,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _warp_row_tile as _warp_row_tile,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    _weight_pair_m as _weight_pair_m,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    iq4_dp4a_step as iq4_dp4a_step,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    iq4_q8_lm_head_warp_row as iq4_q8_lm_head_warp_row,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    warp_reduce_step as warp_reduce_step,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.lm_head_gemv import (
    warp_row_layout as warp_row_layout,
)
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.warp_row import _reduce_mma_splits


@triton.jit
def _iq4_packets_m(word):
    return _packets_m(word, tl.full((), 0xbfad9881, tl.uint32),
                      tl.full((), 0xf6eaddcf, tl.uint32),
                      tl.full((), 0x26190d01, tl.uint32),
                      tl.full((), 0x71594535, tl.uint32))

@triton.jit
def _dot_pair_m(a, b, q0, q1, dot):
    return tl.inline_asm_elementwise(
        """{
        .reg .s32 temp;
        dp4a.s32.s32 temp, $1, $3, $5;
        dp4a.s32.s32 $0, $2, $4, temp;
        }""",
        constraints="=r,r,r,r,r,r", args=[a, b, q0, q1, dot],
        dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _warp_row_tile_m(Q, W, Y, tile_id, N: tl.constexpr, K: tl.constexpr,
                     ROWS: tl.constexpr, NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                     CACHE_MODE: tl.constexpr, MASK_WEIGHTS: tl.constexpr,
                     STREAM_STORE: tl.constexpr):
    E: tl.constexpr = warp_row_layout(NUM_WARPS)
    SHAPE: tl.constexpr = (NUM_WARPS, 32)
    warp, lane = _warp_lanes(NUM_WARPS, E)
    group = lane % 8
    row_base = (tile_id * NUM_WARPS + warp) * ROWS_PER_WARP
    QP = Q.to(tl.pointer_type(tl.uint32))
    WP = W.to(tl.pointer_type(tl.uint64))
    zero = gpu.set_layout(tl.full(SHAPE, 0., tl.float32), E)
    acc = ()
    for _m in tl.static_range(ROWS * ROWS_PER_WARP):
        acc += (zero,)

    for it in tl.range(K // 1024, loop_unroll_factor=1):
        k_block = lane // 8 + 4 * it
        weights = ()
        for r in tl.static_range(ROWS_PER_WARP):
            row = row_base + r
            base = WP + row * ((K // 256) * 17) + k_block * 17
            active = row < N if MASK_WEIGHTS else None
            lo, hi = _weight_pair_m(base, active, CACHE_MODE)
            w0, w1 = _weight_pair_m(base + 1 + 2 * group, active, CACHE_MODE)
            w2, w3 = _weight_pair_m(base + 2 + 2 * group, active, CACHE_MODE)
            weights += ((_half_scale(lo), _iq4_scale_m(lo, hi, group),
                         (_iq4_packets_m(w0), _iq4_packets_m(w1),
                          _iq4_packets_m(w2), _iq4_packets_m(w3))),)

        next_acc = ()
        for m in tl.static_range(ROWS):
            q = QP + (m * (K // 32) + lane + 32 * it) * 9
            dx = _half_scale(tl.load(q, eviction_policy="evict_last"))
            q0, q1 = (), ()
            for j in tl.static_range(4):
                q0 += (tl.load(q + 1 + j, eviction_policy="evict_last"),)
                q1 += (tl.load(q + 5 + j, eviction_policy="evict_last"),)
            for r in tl.static_range(ROWS_PER_WARP):
                dw, scale, packets = weights[r]
                dot = gpu.set_layout(tl.full(SHAPE, 0, tl.int32), E)
                for j in tl.static_range(4):
                    a, b = packets[j]
                    dot = _dot_pair_m(a, b, q0[j], q1[j], dot)
                next_acc += (tl.fma(dw * dx, (scale * dot).to(tl.float32),
                                    acc[m * ROWS_PER_WARP + r]),)
        acc = next_acc

    index = row_base + lane
    for m in tl.static_range(ROWS):
        reduced = ()
        for r in tl.static_range(0, ROWS_PER_WARP - 1, 2):
            a, b = _reduce_glu(acc[m * ROWS_PER_WARP + r], acc[m * ROWS_PER_WARP + r + 1])
            reduced += (a, b)
        if ROWS_PER_WARP == 1:
            value = acc[m]
            for stage in tl.static_range(5):
                value = warp_reduce_step(value, 16 >> stage)
            reduced += (value,)
        output = reduced[0]
        for r in tl.static_range(1, ROWS_PER_WARP):
            output = tl.where(lane == r, reduced[r], output)
        _store_logit_m(Y + m * N + index, output, (lane < ROWS_PER_WARP) & (index < N),
                       STREAM_STORE)

@triton.jit
def iq4_q8_lm_head_warp_row_m(Q, W, U, Y, Z, N: tl.constexpr, K: tl.constexpr,
                              MODE: tl.constexpr, ROWS: tl.constexpr = 6,
                              NUM_WARPS: tl.constexpr = 4, ROWS_PER_WARP: tl.constexpr = 1,
                              CACHE_MODE: tl.constexpr = 0, GRID_CTAS: tl.constexpr = 0,
                              STREAM_STORE: tl.constexpr = False):
    tl.static_assert(ROWS >= 1 and ROWS <= 6 and MODE == 0)
    tl.static_assert(K % 1024 == 0 and N * (K // 256) * 136 < 2147483648)
    tl.static_assert((ROWS_PER_WARP == 1 or ROWS_PER_WARP == 2 or ROWS_PER_WARP == 4)
                     and (NUM_WARPS == 4 or NUM_WARPS == 8))
    TILE: tl.constexpr = NUM_WARPS * ROWS_PER_WARP
    pid = tl.program_id(0)
    if GRID_CTAS == 0:
        _warp_row_tile_m(Q, W, Y, pid, N, K, ROWS, NUM_WARPS, ROWS_PER_WARP,
                         CACHE_MODE, N % TILE != 0, STREAM_STORE)
    else:
        for step in range(tl.cdiv(N, GRID_CTAS * TILE)):
            _warp_row_tile_m(Q, W, Y, pid + step * GRID_CTAS, N, K, ROWS, NUM_WARPS,
                             ROWS_PER_WARP, CACHE_MODE, N % (TILE * GRID_CTAS) != 0,
                             STREAM_STORE)

@triton.jit
def _lane_read_m(x, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=r,r,r", args=[x.to(tl.uint32, bitcast=True), lane],
        dtype=tl.uint32, is_pure=False, pack=1,
    ).to(x.dtype, bitcast=True)

@triton.jit
def _mma_word_m(base, active, lane, s, LOAD_MODE: tl.constexpr, CACHE_MODE: tl.constexpr):
    thread = lane % 4
    if LOAD_MODE == 0:
        ptr = base.to(tl.pointer_type(tl.uint32)) + 2 + 4 * s + thread
        CACHE: tl.constexpr = ".cg" if (CACHE_MODE == 1 or CACHE_MODE == 3) else ""
        EVICT: tl.constexpr = "evict_first" if CACHE == "" else ""
        return tl.load(ptr, active, 0 if active is not None else None,
                       cache_modifier=CACHE, eviction_policy=EVICT)
    lo, hi = _weight_pair_m(base + 1 + 4 * (s // 2) + thread, active, CACHE_MODE)
    source = (lane & 28) + (thread // 2) + (s % 2) * 2
    return tl.where(thread % 2 == 0, _lane_read_m(lo, source), _lane_read_m(hi, source))

@triton.jit
def _mma_dot_m(a0, a1, a2, a3, b0, b1):
    return tl.inline_asm_elementwise(
        """{
        .reg .s32 z;
        mov.s32 z, 0;
        mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
            {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {z,z,z,z};
        }""",
        constraints="=r,=r,=r,=r,r,r,r,r,r,r", args=[a0, a1, a2, a3, b0, b1],
        dtype=(tl.int32, tl.int32, tl.int32, tl.int32), is_pure=False, pack=1,
    )

@triton.jit
def _mma_tile_m(Q, W, Y, tile_id, N: tl.constexpr, K: tl.constexpr,
                ROWS: tl.constexpr, NUM_WARPS: tl.constexpr, K_SPLIT: tl.constexpr,
                LOAD_MODE: tl.constexpr, CACHE_MODE: tl.constexpr, MASK_WEIGHTS: tl.constexpr,
                STREAM_STORE: tl.constexpr, FACTOR_DW: tl.constexpr, REUSE_SMEM: tl.constexpr):
    E: tl.constexpr = warp_row_layout(NUM_WARPS)
    N_WARPS: tl.constexpr = NUM_WARPS // K_SPLIT
    warp, lane = _warp_lanes(NUM_WARPS, E)
    nw, kw = warp // K_SPLIT, warp % K_SPLIT
    group, thread = lane // 4, lane % 4
    row0 = (tile_id * N_WARPS + nw) * 16 + group
    row1 = row0 + 8
    active = row0 < N if MASK_WEIGHTS else None
    QP = Q.to(tl.pointer_type(tl.uint32))
    WP = W.to(tl.pointer_type(tl.uint64))
    zero = gpu.set_layout(tl.full((NUM_WARPS, 32), 0., tl.float32), E)
    acc = (zero, zero, zero, zero)

    for step in tl.range(K // (256 * K_SPLIT), loop_unroll_factor=1):
        sb = kw + step * K_SPLIT
        base0 = WP + (row0 * (K // 256) + sb) * 17
        base1 = WP + (row1 * (K // 256) + sb) * 17
        lo0, hi0 = _weight_pair_m(base0, active, CACHE_MODE)
        lo1, hi1 = _weight_pair_m(base1, active, CACHE_MODE)
        dw0, dw1 = _half_scale(lo0), _half_scale(lo1)
        sums = (zero, zero, zero, zero) if FACTOR_DW else acc
        for s in tl.static_range(8):
            w0 = _mma_word_m(base0, active, lane, s, LOAD_MODE, CACHE_MODE)
            w1 = _mma_word_m(base1, active, lane, s, LOAD_MODE, CACHE_MODE)
            a0, a2 = _iq4_packets_m(w0)
            a1, a3 = _iq4_packets_m(w1)
            q = QP + (group * (K // 32) + sb * 8 + s) * 9
            b0 = tl.load(q + 1 + thread, group < ROWS, 0, eviction_policy="evict_last")
            b1 = tl.load(q + 5 + thread, group < ROWS, 0, eviction_policy="evict_last")
            dx = _half_scale(tl.load(q, group < ROWS, 0, eviction_policy="evict_last"))
            dx0 = _lane_read_m(dx, 8 * thread)
            dx1 = _lane_read_m(dx, 8 * thread + 4)
            d0, d1, d2, d3 = _mma_dot_m(a0, a1, a2, a3, b0, b1)
            sg0, sg1 = _iq4_scale_m(lo0, hi0, s), _iq4_scale_m(lo1, hi1, s)
            scales = (dx0, dx1, dx0, dx1) if FACTOR_DW else (dw0 * dx0, dw0 * dx1, dw1 * dx0, dw1 * dx1)
            sums = (tl.fma(scales[0], (d0 * sg0).to(tl.float32), sums[0]),
                    tl.fma(scales[1], (d1 * sg0).to(tl.float32), sums[1]),
                    tl.fma(scales[2], (d2 * sg1).to(tl.float32), sums[2]),
                    tl.fma(scales[3], (d3 * sg1).to(tl.float32), sums[3]))
        if FACTOR_DW:
            acc = (tl.fma(dw0, sums[0], acc[0]), tl.fma(dw0, sums[1], acc[1]),
                   tl.fma(dw1, sums[2], acc[2]), tl.fma(dw1, sums[3], acc[3]))
        else:
            acc = sums

    if K_SPLIT == 2:
        acc = _reduce_mma_splits(acc, nw, kw, lane, E, NUM_WARPS, K_SPLIT)
        if REUSE_SMEM:
            tl.debug_barrier()

    m0, m1 = 2 * thread, 2 * thread + 1
    valid = (kw == 0) & (row0 < N)
    _store_logit_m(Y + m0 * N + row0, acc[0], valid & (m0 < ROWS), STREAM_STORE)
    _store_logit_m(Y + m1 * N + row0, acc[1], valid & (m1 < ROWS), STREAM_STORE)
    _store_logit_m(Y + m0 * N + row1, acc[2], valid & (m0 < ROWS), STREAM_STORE)
    _store_logit_m(Y + m1 * N + row1, acc[3], valid & (m1 < ROWS), STREAM_STORE)

@triton.jit
def iq4_q8_lm_head_mma_m(Q, W, U, Y, Z, N: tl.constexpr, K: tl.constexpr,
                         MODE: tl.constexpr, ROWS: tl.constexpr = 6,
                         NUM_WARPS: tl.constexpr = 4, K_SPLIT: tl.constexpr = 1,
                         LOAD_MODE: tl.constexpr = 1, CACHE_MODE: tl.constexpr = 2,
                         GRID_CTAS: tl.constexpr = 0, STREAM_STORE: tl.constexpr = False,
                         FACTOR_DW: tl.constexpr = False):
    tl.static_assert(ROWS >= 1 and ROWS <= 6 and MODE == 0 and N % 16 == 0)
    tl.static_assert((K_SPLIT == 1 or K_SPLIT == 2) and (NUM_WARPS == 4 or NUM_WARPS == 8))
    tl.static_assert(K % (256 * K_SPLIT) == 0 and N * (K // 256) * 136 < 2147483648)
    TILE: tl.constexpr = (NUM_WARPS // K_SPLIT) * 16
    pid = tl.program_id(0)
    if GRID_CTAS == 0:
        _mma_tile_m(Q, W, Y, pid, N, K, ROWS, NUM_WARPS, K_SPLIT, LOAD_MODE, CACHE_MODE,
                    N % TILE != 0, STREAM_STORE, FACTOR_DW, False)
    else:
        for step in range(tl.cdiv(N, GRID_CTAS * TILE)):
            _mma_tile_m(Q, W, Y, pid + step * GRID_CTAS, N, K, ROWS, NUM_WARPS, K_SPLIT,
                        LOAD_MODE, CACHE_MODE, N % (TILE * GRID_CTAS) != 0,
                        STREAM_STORE, FACTOR_DW, True)
