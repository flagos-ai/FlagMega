# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary SM90 row tasks for two IQ4_XS projections of one routed token."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _accumulate as _accumulate,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _load_activation as _load_activation,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _load_u64 as _load_u64,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _load_weights as _load_weights,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _pack_q8 as _pack_q8,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _pair_block as _pair_block,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _quantize_q8_1 as _quantize_q8_1,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _shuffle_xor as _shuffle_xor,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _store_q8 as _store_q8,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    routed_gate_up_v2 as routed_gate_up_v2,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _accumulate_pair as _accumulate_pair,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _direct_q8_packets as _direct_q8_packets,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _fold_pair as _fold_pair,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _iq4_xs_packets_with_tables as _iq4_xs_packets_with_tables,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _load_pair_weights as _load_pair_weights,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _load_weight_word as _load_weight_word,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _load_x4 as _load_x4,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _max_abs_x4 as _max_abs_x4,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _pack_x4 as _pack_x4,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _prepare_q8_1 as _prepare_q8_1,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _q8_1_reciprocal as _q8_1_reciprocal,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _q8_1_round as _q8_1_round,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _q8_parameters as _q8_parameters,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _shfl_idx_reg as _shfl_idx_reg,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _shuffle_from as _shuffle_from,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _store_q8_packets as _store_q8_packets,
)
from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_quantization import (
    _store_shared_word as _store_shared_word,
)


@triton.jit
def _prepare_x_deq_transposed(value, x_deq, stripe, lane, active, VECTOR_SOURCE: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    ptr = value + group * 32 + sublane * 4
    if VECTOR_SOURCE:
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            """{ .reg .pred p; setp.ne.u32 p, $5, 0;
            @!p mov.f32 $0, 0f00000000;
            @!p mov.f32 $1, 0f00000000;
            @!p mov.f32 $2, 0f00000000;
            @!p mov.f32 $3, 0f00000000;
            @p ld.global.v4.f32 {$0, $1, $2, $3}, [$4]; }""",
            "=f,=f,=f,=f,l,r", [ptr, active.to(tl.int32)],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        x0 = tl.load(ptr, active, 0.).to(tl.float32)
        x1 = tl.load(ptr + 1, active, 0.).to(tl.float32)
        x2 = tl.load(ptr + 2, active, 0.).to(tl.float32)
        x3 = tl.load(ptr + 3, active, 0.).to(tl.float32)
    maximum = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _shuffle_xor(maximum, 4 >> step))
    inverse = tl.div_rn(127., tl.where(maximum > 0., maximum, 1.))
    scale = tl.where(maximum > 0., tl.div_rn(1., inverse), 0.)
    d0 = libdevice.round(x0 * inverse) * scale
    d1 = libdevice.round(x1 * inverse) * scale
    d2 = libdevice.round(x2 * inverse) * scale
    d3 = libdevice.round(x3 * inverse) * scale
    s = sublane >> 1
    tk0 = (sublane & 1) * 4
    gmask = group & 7
    base = x_deq + group * 32 + s
    _store_shared_word(base + ((tk0 + 0) ^ gmask) * 4, d0, active)
    _store_shared_word(base + ((tk0 + 1) ^ gmask) * 4, d1, active)
    _store_shared_word(base + ((tk0 + 2) ^ gmask) * 4, d2, active)
    _store_shared_word(base + ((tk0 + 3) ^ gmask) * 4, d3, active)

@triton.jit
def _decode_and_fma_one(ws, pa, pb, sel_byte, x0, x1, x2, x3, k128_acc, FIRST: tl.constexpr):
    t0 = tl.full((), 0xbfad9881, tl.uint32)
    t1 = tl.full((), 0xf6eaddcf, tl.uint32)
    t2 = tl.full((), 0x26190d01, tl.uint32)
    t3 = tl.full((), 0x71594535, tl.uint32)
    # Match the reference's first product and subsequent FMA order within K128.
    if FIRST:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 idx, sel, lo, hi, pk; .reg .s32 b; .reg .f32 wv, q;
            prmt.b32 idx, $2, $3, $4;
            and.b32 sel, idx, 0x8888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x3210;
            and.b32 idx, idx, 0x7777;
            prmt.b32 lo, $5, $6, idx;
            prmt.b32 hi, $7, $8, idx;
            prmt.b32 pk, lo, hi, sel;
            bfe.s32 b, pk, 16, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; mul.rn.f32 $0, wv, $10;
            bfe.s32 b, pk,  0, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9,  $0;
            bfe.s32 b, pk,  8, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $11, $0;
            bfe.s32 b, pk, 24, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $12, $0;
            }""",
            "=f,f,r,r,r,r,r,r,r,f,f,f,f",
            [ws, pa, pb, sel_byte, t0, t1, t2, t3, x0, x1, x2, x3],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 idx, sel, lo, hi, pk; .reg .s32 b; .reg .f32 wv, q;
            prmt.b32 idx, $2, $3, $4;
            and.b32 sel, idx, 0x8888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x3210;
            and.b32 idx, idx, 0x7777;
            prmt.b32 lo, $5, $6, idx;
            prmt.b32 hi, $7, $8, idx;
            prmt.b32 pk, lo, hi, sel;
            bfe.s32 b, pk,  0, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9,  $13;
            bfe.s32 b, pk, 16, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $10, $0;
            bfe.s32 b, pk,  8, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $11, $0;
            bfe.s32 b, pk, 24, 8; cvt.rn.f32.s32 q, b; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $12, $0;
            }""",
            "=f,f,r,r,r,r,r,r,r,f,f,f,f,f",
            [ws, pa, pb, sel_byte, t0, t1, t2, t3, x0, x1, x2, x3, k128_acc],
            dtype=tl.float32, is_pure=True, pack=1,
        )

@triton.jit
def _pair_step_a_simt(weights, lane):
    header, scales, w0, w1 = weights
    even = (lane & 1) == 0
    recv = _shuffle_xor(tl.where(even, w1, w0), 1)
    wa = tl.where(even, w0, recv)
    wb = tl.where(even, recv, w1)
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    grp = (lane >> 1) & 7
    code = ((scales >> (4 * grp)) & 15) | (((header >> (16 + 2 * grp)) & 3) << 4)
    ws = delta * (code.to(tl.float32) - 32.)
    return ws, wa, wb

@triton.jit
def _accumulate_exact_simt_pair(g_weights, u_weights, lane, x_deq, x_k128_group0,
                                gate_acc, up_acc, FULL_PAIR: tl.constexpr):
    tk = lane & 7
    base_lane = lane & 24
    sel_byte = (0x40 + (tk & 3) * 0x11).to(tl.uint32)
    src_off = base_lane + (tk >> 2)
    g_ws0, g_wa, g_wb = _pair_step_a_simt(g_weights, lane)
    u_ws0, u_wa, u_wb = _pair_step_a_simt(u_weights, lane)
    g_k128 = tl.full((), 0., tl.float32)
    u_k128 = tl.full((), 0., tl.float32)
    for g in tl.static_range(4):
        xg = x_k128_group0 + g
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [x_deq + xg * 32 + (tk ^ (xg & 7)) * 4],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
        src = src_off + 2 * g
        g_ws = _shfl_idx_reg(g_ws0, src)
        g_pa = _shfl_idx_reg(g_wa, src)
        g_pb = _shfl_idx_reg(g_wb, src)
        u_ws = _shfl_idx_reg(u_ws0, src)
        u_pa = _shfl_idx_reg(u_wa, src)
        u_pb = _shfl_idx_reg(u_wb, src)
        g_k128 = _decode_and_fma_one(g_ws, g_pa, g_pb, sel_byte, x0, x1, x2, x3, g_k128, g == 0)
        u_k128 = _decode_and_fma_one(u_ws, u_pa, u_pb, sel_byte, x0, x1, x2, x3, u_k128, g == 0)

    # Match the reference blocked reduction before folding the K128 chunks.
    for step in tl.static_range(3):
        off = 1 if step == 0 else (4 if step == 1 else 2)
        g_k128 = g_k128 + _shuffle_xor(g_k128, off)
        u_k128 = u_k128 + _shuffle_xor(u_k128, off)
    gate_acc = (gate_acc + g_k128) + _shuffle_from(g_k128, 8)
    up_acc = (up_acc + u_k128) + _shuffle_from(u_k128, 8)
    if FULL_PAIR:
        gate_acc = (gate_acc + _shuffle_from(g_k128, 16)) + _shuffle_from(g_k128, 24)
        up_acc = (up_acc + _shuffle_from(u_k128, 16)) + _shuffle_from(u_k128, 24)
    return gate_acc, up_acc

@triton.jit
def _routed_gate_up_simt(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                         TILE: tl.constexpr, WARPS: tl.constexpr,
                         GATE_ALIGNED: tl.constexpr, UP_ALIGNED: tl.constexpr,
                         VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr,
                         PRE_LOAD: tl.constexpr, PIPELINE: tl.constexpr):
    tl.static_assert(K % 256 == 0 and N % TILE == 0 and TILE % WARPS == 0)
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    ROWS: tl.constexpr = TILE // WARPS
    task = tl.program_id(0)
    route = task // (N // TILE)
    row_start = task % (N // TILE) * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    warp = tl.broadcast_to(warp, (WARPS, 32))
    lane = tl.broadcast_to(lane, (WARPS, 32))
    block = lane >> 4
    row = row_start + warp * ROWS
    weight_offset = ((expert * N + row) * BLOCKS + block) * 136
    packet_offset = 8 + (lane & 15) * 8
    gate_base = (gate + weight_offset, gate + weight_offset + packet_offset)
    up_base = (up + weight_offset, up + weight_offset + packet_offset)
    gate_weights, up_weights = (), ()
    if PRE_LOAD:
        for r in tl.static_range(ROWS):
            gate_weights += (_load_pair_weights(gate_base, block < BLOCKS, r * BLOCKS * 136,
                                               GATE_ALIGNED, CACHE, False),)
            up_weights += (_load_pair_weights(up_base, block < BLOCKS, r * BLOCKS * 136,
                                             UP_ALIGNED, CACHE, False),)

    deq_mem = gpu.alloc((triton.next_power_of_2(K),), tl.float32,
                        nv_mma_shared_layout=False, alignment_bytes=16)
    x_deq = gpu.local_ptr(deq_mem, (0,))
    for step in tl.static_range(triton.cdiv(K // 128, WARPS)):
        stripe = step * WARPS + warp
        _prepare_x_deq_transposed(value, x_deq, stripe, lane, stripe < K // 128, VECTOR_SOURCE)
    tl.debug_barrier()

    gate_acc, up_acc = (), ()
    for _r in tl.static_range(ROWS):
        zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
        gate_acc += (zero,)
        up_acc += (zero,)
    k128_chunk = lane >> 3
    for pair in tl.static_range(PAIRS):
        full_pair = pair * 2 + 1 < BLOCKS
        active = (pair * 2 + block) < BLOCKS
        x_k128_group0 = (pair * 4 + (k128_chunk if full_pair else (k128_chunk & 1))) * 4
        gate_next, up_next, gate_sum, up_sum = (), (), (), ()
        for r in tl.static_range(ROWS):
            if (pair == 0 and PRE_LOAD) or (pair > 0 and PIPELINE):
                g, u = gate_weights[r], up_weights[r]
            else:
                g = _load_pair_weights(gate_base, active, (r * BLOCKS + 2 * pair) * 136,
                                       GATE_ALIGNED, CACHE, True)
                u = _load_pair_weights(up_base, active, (r * BLOCKS + 2 * pair) * 136,
                                       UP_ALIGNED, CACHE, True)
            if PIPELINE and pair + 1 < PAIRS:
                following = (2 * (pair + 1) + block) < BLOCKS
                gate_next += (_load_pair_weights(gate_base, following, (r * BLOCKS + 2 * (pair + 1)) * 136,
                                                GATE_ALIGNED, CACHE, False),)
                up_next += (_load_pair_weights(up_base, following, (r * BLOCKS + 2 * (pair + 1)) * 136,
                                              UP_ALIGNED, CACHE, False),)
            gs, us = _accumulate_exact_simt_pair(g, u, lane, x_deq, x_k128_group0,
                                                 gate_acc[r], up_acc[r], full_pair)
            gate_sum += (gs,)
            up_sum += (us,)
        gate_weights, up_weights = gate_next, up_next
        gate_acc, up_acc = gate_sum, up_sum

    for r in tl.static_range(ROWS):
        g = gate_acc[r]
        tl.store(result + route * N + row + r, (g * tl.sigmoid(g)) * up_acc[r], lane == 0)

@triton.jit
def _routed_gate_up_pairs(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                          TILE: tl.constexpr, WARPS: tl.constexpr,
                          GATE_ALIGNED: tl.constexpr, UP_ALIGNED: tl.constexpr,
                          VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr,
                          PRE_LOAD: tl.constexpr, PIPELINE: tl.constexpr,
                          EXACT_DIV: tl.constexpr, NO_SMEM: tl.constexpr):
    """Compute IQ4_XS gate/up with one pending pair per pipelined row."""
    tl.static_assert(K % 256 == 0 and TILE % WARPS == 0)
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    FULL_PAIRS: tl.constexpr = K % 512 == 0
    SMEM_K: tl.constexpr = triton.next_power_of_2(K)
    ROWS: tl.constexpr = TILE // WARPS
    ROW_BATCH: tl.constexpr = 1 if PIPELINE else ROWS
    TILES: tl.constexpr = triton.cdiv(N, TILE)
    tl.static_assert(not NO_SMEM or ROWS == 1)
    task = tl.program_id(0)
    route = task // TILES
    row_start = task % TILES * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))[:, None]
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    warp = tl.broadcast_to(warp, (WARPS, 32))
    lane = tl.broadcast_to(lane, (WARPS, 32))
    group, chunk, block = lane >> 1, lane & 1, lane >> 4
    row = row_start + warp * ROWS
    packet_offset = 8 + (lane & 15) * 8

    if not NO_SMEM:
        code_mem = gpu.alloc((SMEM_K // 8,), tl.uint64, nv_mma_shared_layout=False, alignment_bytes=16)
        scale_mem = gpu.alloc((SMEM_K // 32,), tl.float32, nv_mma_shared_layout=False, alignment_bytes=16)
        codes = gpu.local_ptr(code_mem, (0,))
        scales = gpu.local_ptr(scale_mem, (0,))
        words = codes.to(tl.pointer_type(tl.uint32, 3))

    tables = (tl.full((), 0xbfad9881, tl.uint32), tl.full((), 0xf6eaddcf, tl.uint32),
              tl.full((), 0x26190d01, tl.uint32), tl.full((), 0x71594535, tl.uint32))
    for r in tl.static_range(ROWS // ROW_BATCH):
        gate_bases, up_bases = (), ()
        gate_weights, up_weights = (), ()
        gate_acc, up_acc = (), ()
        for j in tl.static_range(ROW_BATCH):
            output_row = row + r * ROW_BATCH + j
            weight_row = tl.minimum(output_row, N - 1) if N % TILE else output_row
            offset = ((expert * N + weight_row) * BLOCKS + block) * 136
            g_base = (gate + offset, gate + offset + packet_offset)
            u_base = (up + offset, up + offset + packet_offset)
            gate_bases += (g_base,)
            up_bases += (u_base,)
            if PRE_LOAD:
                first = tl.full((), True, tl.int1) if BLOCKS >= 2 else block == 0
                gate_weights += (_load_pair_weights(g_base, first, 0, GATE_ALIGNED, CACHE, False),)
                up_weights += (_load_pair_weights(u_base, first, 0, UP_ALIGNED, CACHE, False),)
            zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
            gate_acc += (zero,)
            up_acc += (zero,)

        if r == 0 and not NO_SMEM:
            for step in tl.static_range(triton.cdiv(K // 128, WARPS)):
                stripe = step * WARPS + warp
                _prepare_q8_1(value, words, scales, stripe, lane, stripe < K // 128,
                              BLOCKS, VECTOR_SOURCE, EXACT_DIV)
            tl.debug_barrier()

        for pair in tl.static_range(PAIRS):
            full_pair = pair * 2 + 1 < BLOCKS
            input_group = group if full_pair else group & 7
            if NO_SMEM:
                activation = _direct_q8_packets(value, pair * 16 + input_group, chunk,
                                                VECTOR_SOURCE, EXACT_DIV)
            else:
                x_low = tl.load(codes + pair * 64 + input_group * 2 + chunk)
                x_high = tl.load(codes + pair * 64 + (32 if full_pair else 16) + (input_group ^ 4) * 2 + chunk)
                x_scale = tl.load(scales + pair * 16 + input_group)
                activation = (x_low.to(tl.uint32), x_high.to(tl.uint32),
                              (x_low >> 32).to(tl.uint32), (x_high >> 32).to(tl.uint32), x_scale)
            gate_next, up_next, gate_sum, up_sum = (), (), (), ()
            for j in tl.static_range(ROW_BATCH):
                if (pair == 0 and PRE_LOAD) or (pair > 0 and PIPELINE):
                    g, u = gate_weights[j], up_weights[j]
                else:
                    active = tl.full((), True, tl.int1) if FULL_PAIRS else pair * 2 + block < BLOCKS
                    g = _load_pair_weights(gate_bases[j], active, pair * 272, GATE_ALIGNED, CACHE, True)
                    u = _load_pair_weights(up_bases[j], active, pair * 272, UP_ALIGNED, CACHE, True)
                if PIPELINE and pair + 1 < PAIRS:
                    following = tl.full((), True, tl.int1) if FULL_PAIRS else (pair + 1) * 2 + block < BLOCKS
                    gate_next += (_load_pair_weights(gate_bases[j], following, (pair + 1) * 272,
                                                     GATE_ALIGNED, CACHE, False),)
                    up_next += (_load_pair_weights(up_bases[j], following, (pair + 1) * 272,
                                                   UP_ALIGNED, CACHE, False),)
                gate_sum += (_accumulate_pair(g, group, activation, gate_acc[j], tables, full_pair),)
                up_sum += (_accumulate_pair(u, group, activation, up_acc[j], tables, full_pair),)
            gate_weights, up_weights = gate_next, up_next
            gate_acc, up_acc = gate_sum, up_sum

        for j in tl.static_range(ROW_BATCH):
            g = gate_acc[j]
            sigmoid = tl.div_rn(1.0, 1.0 + tl.exp(-g)) if EXACT_DIV else tl.sigmoid(g)
            output_row = row + r * ROW_BATCH + j
            tl.store(result + route * N + output_row, (g * sigmoid) * up_acc[j],
                     (lane == 0) & (output_row < N))

@triton.jit
def routed_gate_up_v3(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      VECTOR_SOURCE: tl.constexpr = True, CACHE: tl.constexpr = "",
                      PRE_LOAD: tl.constexpr = True, PIPELINE: tl.constexpr = True):
    _routed_gate_up_pairs(value, ids, gate, up, result, K, N, TILE, WARPS, GATE_ALIGNED,
                          UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE, False, False)

@triton.jit
def routed_gate_up_v4(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      VECTOR_SOURCE: tl.constexpr = True, CACHE: tl.constexpr = "",
                      PRE_LOAD: tl.constexpr = True, PIPELINE: tl.constexpr = True,
                      FP32_SIMT: tl.constexpr = False, NO_SMEM: tl.constexpr = False,
                      EXACT_DIV: tl.constexpr = True):
    """Select FP32 SIMT or register-pipelined IQ4_XS DP4A arithmetic."""
    if FP32_SIMT:
        _routed_gate_up_simt(value, ids, gate, up, result, K, N, TILE, WARPS,
                             GATE_ALIGNED, UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE)
    else:
        _routed_gate_up_pairs(value, ids, gate, up, result, K, N, TILE, WARPS, GATE_ALIGNED,
                              UP_ALIGNED, VECTOR_SOURCE, CACHE, PRE_LOAD, PIPELINE, EXACT_DIV, NO_SMEM)
