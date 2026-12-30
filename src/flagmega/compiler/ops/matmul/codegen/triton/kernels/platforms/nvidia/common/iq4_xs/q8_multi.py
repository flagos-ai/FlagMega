# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Multi-row weight-sharing IQ4_XS DP4A and dual RMSNorm Q8_1 kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _iq4_dp4a
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate,
    _iq4_broadcast,
    _iq4_packets,
    _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.q8 import (
    _iq4_global_q8_half,
    rms_norm_q8_1_row,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair,
    _iq4_fold_k128,
)


@triton.jit
def _iq4_decode_half(s0, s1, w0, w1, group, tables):
    delta = s0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    low = (s1 >> (group * 4)) & 15
    high = (s0 >> (16 + group * 2)) & 3
    scale = (low | (high << 4)).to(tl.int32) - 32
    q0, q2 = _iq4_packets(w0, tables[0], tables[1], tables[2], tables[3])
    q1, q3 = _iq4_packets(w1, tables[0], tables[1], tables[2], tables[3])
    return q0, q1, q2, q3, delta * scale.to(tl.float32)


@triton.jit
def _iq4_dot_decoded(q0, q1, q2, q3, x0, x1, x2, x3):
    dot = _iq4_dp4a(q0, x0, 0)
    dot = _iq4_dp4a(q1, x1, dot)
    dot = _iq4_dp4a(q2, x2, dot)
    return _iq4_dp4a(q3, x3, dot)


@triton.jit
def iq4_xs_dp4a_q8_rows_m(
    packed,
    scales,
    weight,
    destination,
    K: tl.constexpr,
    TILE: tl.constexpr,
    WARPS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    ROWS_M: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = False,
):
    """Multi-row (M=2..6) weight-sharing IQ4_XS DP4A over hoisted Q8_1 packets."""
    tl.static_assert(K > 0 and K % 512 == 0)
    tl.static_assert(ROWS_M >= 2 and ROWS_M <= 6)
    rows: tl.constexpr = TILE // WARPS
    tl.static_assert(rows >= 1 and WARPS * rows == TILE)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    part = lane & 15
    blocks: tl.constexpr = K // 256
    pairs: tl.constexpr = K // 512
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    row_base = warp * rows
    zero = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)

    PREFETCH: tl.constexpr = ROWS_M <= 4
    if PREFETCH:
        pending = _iq4_fetch_pair(weight, row_base, lane, 0, blocks, ALIGNMENT, True)
    for row in tl.range(rows, loop_unroll_factor=1):
        row_id = row_base + row
        accums = ()
        comps = ()
        for _m in tl.static_range(ROWS_M):
            accums += (zero,)
            comps += (zero,)
        for pair in tl.range(pairs, loop_unroll_factor=1):
            if PREFETCH:
                s0, s1, w0, w1 = pending
                if pair + 1 < pairs:
                    pending = _iq4_fetch_pair(weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
                elif row + 1 < rows:
                    pending = _iq4_fetch_pair(weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
            else:
                s0, s1, w0, w1 = _iq4_fetch_pair(weight, row_id, lane, pair, blocks, ALIGNMENT, True)
            q0, q1, q2, q3, weight_scale = _iq4_decode_half(s0, s1, w0, w1, part >> 1, tables)
            group = (pair * 2 + (lane >> 4)) * 8 + (part >> 1)
            next_acc = ()
            next_comp = ()
            for m in tl.static_range(ROWS_M):
                x0, x1, x2, x3 = _iq4_global_q8_half(packed + m * PACKED_ROW_STRIDE, group, part & 1)
                act_scale = tl.load(scales + m * SCALES_ROW_STRIDE + group)
                dot = _iq4_dot_decoded(q0, q1, q2, q3, x0, x1, x2, x3)
                acc_m = accums[m]
                comp_m = comps[m]
                if SIMT_K128_ORDER:
                    k128 = _iq4_fold_k128(dot, (weight_scale, act_scale))
                    for first_lane in tl.static_range(0, 32, 8):
                        acc_m, comp_m = _iq4_accumulate(
                            acc_m, comp_m, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                        )
                else:
                    acc_m += weight_scale * (dot.to(tl.float32) * act_scale)
                next_acc += (acc_m,)
                next_comp += (comp_m,)
            accums = next_acc
            comps = next_comp
        for m in tl.static_range(ROWS_M):
            acc_m = accums[m]
            if not SIMT_K128_ORDER:
                for shift in tl.static_range(5):
                    acc_m += _iq4_xor(acc_m, 16 >> shift)
            tl.store(destination + m * OUT_ROW_STRIDE + row_id + lane * 0, acc_m, lane == 0)


@triton.jit
def iq4_xs_dp4a_q8_glu_rows_m(
    packed,
    scales,
    gate_weight,
    up_weight,
    destination,
    K: tl.constexpr,
    TILE: tl.constexpr,
    WARPS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    ROWS_M: tl.constexpr,
    PACKED_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = False,
):
    """Multi-row (M=2..6) weight-sharing paired Gate+Up IQ4_XS DP4A with BF16 SwiGLU."""
    tl.static_assert(K > 0 and K % 512 == 0)
    tl.static_assert(ROWS_M >= 2 and ROWS_M <= 6)
    rows: tl.constexpr = TILE // WARPS
    tl.static_assert(rows >= 1 and WARPS * rows == TILE)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    part = lane & 15
    blocks: tl.constexpr = K // 256
    pairs: tl.constexpr = K // 512
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    row_base = warp * rows
    zero = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)

    PREFETCH: tl.constexpr = ROWS_M <= 3
    if PREFETCH:
        pending_g = _iq4_fetch_pair(gate_weight, row_base, lane, 0, blocks, ALIGNMENT, True)
        pending_u = _iq4_fetch_pair(up_weight, row_base, lane, 0, blocks, ALIGNMENT, True)
    for row in tl.range(rows, loop_unroll_factor=1):
        row_id = row_base + row
        acc_g, acc_u, comp_g, comp_u = (), (), (), ()
        for _m in tl.static_range(ROWS_M):
            acc_g += (zero,)
            acc_u += (zero,)
            comp_g += (zero,)
            comp_u += (zero,)
        for pair in tl.range(pairs, loop_unroll_factor=1):
            if PREFETCH:
                gs0, gs1, gw0, gw1 = pending_g
                us0, us1, uw0, uw1 = pending_u
                if pair + 1 < pairs:
                    pending_g = _iq4_fetch_pair(gate_weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
                    pending_u = _iq4_fetch_pair(up_weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
                elif row + 1 < rows:
                    pending_g = _iq4_fetch_pair(gate_weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
                    pending_u = _iq4_fetch_pair(up_weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
            else:
                gs0, gs1, gw0, gw1 = _iq4_fetch_pair(gate_weight, row_id, lane, pair, blocks, ALIGNMENT, True)
                us0, us1, uw0, uw1 = _iq4_fetch_pair(up_weight, row_id, lane, pair, blocks, ALIGNMENT, True)
            gq0, gq1, gq2, gq3, ws_g = _iq4_decode_half(gs0, gs1, gw0, gw1, part >> 1, tables)
            uq0, uq1, uq2, uq3, ws_u = _iq4_decode_half(us0, us1, uw0, uw1, part >> 1, tables)
            group = (pair * 2 + (lane >> 4)) * 8 + (part >> 1)
            ng, nu, ncg, ncu = (), (), (), ()
            for m in tl.static_range(ROWS_M):
                x0, x1, x2, x3 = _iq4_global_q8_half(packed + m * PACKED_ROW_STRIDE, group, part & 1)
                act_scale = tl.load(scales + m * SCALES_ROW_STRIDE + group)
                dot_g = _iq4_dot_decoded(gq0, gq1, gq2, gq3, x0, x1, x2, x3)
                dot_u = _iq4_dot_decoded(uq0, uq1, uq2, uq3, x0, x1, x2, x3)
                ag, cg = acc_g[m], comp_g[m]
                au, cu = acc_u[m], comp_u[m]
                if SIMT_K128_ORDER:
                    kg = _iq4_fold_k128(dot_g, (ws_g, act_scale))
                    ku = _iq4_fold_k128(dot_u, (ws_u, act_scale))
                    for first_lane in tl.static_range(0, 32, 8):
                        ag, cg = _iq4_accumulate(ag, cg, _iq4_broadcast(kg, first_lane), K // 128 >= 32)
                        au, cu = _iq4_accumulate(au, cu, _iq4_broadcast(ku, first_lane), K // 128 >= 32)
                else:
                    ag += ws_g * (dot_g.to(tl.float32) * act_scale)
                    au += ws_u * (dot_u.to(tl.float32) * act_scale)
                ng += (ag,)
                nu += (au,)
                ncg += (cg,)
                ncu += (cu,)
            acc_g, acc_u, comp_g, comp_u = ng, nu, ncg, ncu
        for m in tl.static_range(ROWS_M):
            ag, au = acc_g[m], acc_u[m]
            if not SIMT_K128_ORDER:
                for shift in tl.static_range(5):
                    ag += _iq4_xor(ag, 16 >> shift)
                    au += _iq4_xor(au, 16 >> shift)
            g_bf = ag.to(tl.bfloat16).to(tl.float32)
            u_bf = au.to(tl.bfloat16)
            out = ((g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16) * u_bf).to(tl.bfloat16)
            tl.store(destination + m * OUT_ROW_STRIDE + row_id + lane * 0, out, lane == 0)


@triton.jit
def dual_rms_norm_q8_1_row(
    src0,
    w0,
    src1,
    w1,
    packed_out,
    scales_out,
    half_idx,
    K_HALF: tl.constexpr,
    EPS0: tl.constexpr,
    WB0: tl.constexpr,
    FP32_MUL0: tl.constexpr,
    EPS1: tl.constexpr,
    WB1: tl.constexpr,
    FP32_MUL1: tl.constexpr,
    WARPS: tl.constexpr,
    EXACT_DIV: tl.constexpr = False,
):
    """Fused dual RMSNorm + concat + IQ4-ordered Q8_1 quantization (2 CTAs per row)."""
    if half_idx == 0:
        rms_norm_q8_1_row(
            src0, w0, packed_out, scales_out,
            K_HALF, EPS0, WB0, FP32_MUL0, WARPS, EXACT_DIV,
        )
    else:
        rms_norm_q8_1_row(
            src1, w1,
            packed_out + (K_HALF // 32) * 8,
            scales_out + (K_HALF // 32),
            K_HALF, EPS1, WB1, FP32_MUL1, WARPS, EXACT_DIV,
        )
