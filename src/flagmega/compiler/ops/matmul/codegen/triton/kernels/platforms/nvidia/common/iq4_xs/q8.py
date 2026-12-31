# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Zero-SMEM hoisted Q8_1 quantization and warp-per-row IQ4_XS DP4A kernels."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_quantize_four,
    _iq4_quantize_word,
    _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair,
    _iq4_fold_k128,
)


@triton.jit
def _iq4_global_q8_half(packed, group, half):
    return tl.inline_asm_elementwise(
        "ld.global.ca.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        [packed + group * 8 + half * 4],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def quantize_q8_1_group_tile(
    source,
    packed_out,
    scales_out,
    first_group,
    K: tl.constexpr,
    WARPS: tl.constexpr,
    WIDE_SOURCE: tl.constexpr,
    EXACT_DIV: tl.constexpr = False,
):
    """Quantize 4*WARPS consecutive 32-element groups into global IQ4-ordered Q8_1 packets."""
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    slots: tl.constexpr = 4 * WARPS
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    group = first_group + group_local
    valid = group < (K // 32)
    word, scale, slot = _iq4_quantize_word(source, group, lane, K, WIDE_SOURCE, valid, EXACT_DIV)
    tl.store(packed_out + group * 8 + slot, word, valid)
    tl.store(scales_out + group + lane * 0, scale, valid & (lane == 0))


@triton.jit
def rms_norm_q8_1_row(
    source,
    weight,
    packed_out,
    scales_out,
    K: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    FP32_SCALE_MUL: tl.constexpr,
    WARPS: tl.constexpr,
    EXACT_DIV: tl.constexpr = False,
    norm_out=None,
    STORE_NORM: tl.constexpr = False,
):
    """Single-CTA fused RMSNorm + IQ4-ordered Q8_1 quantization (keeps row in registers)."""
    tl.static_assert(K % (WARPS * 128) == 0)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    slots: tl.constexpr = 4 * WARPS
    iters: tl.constexpr = (K // 32) // slots
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    ss = tle.gpu.set_layout(tl.full((slots, 8), 0.0, tl.float32), layout)
    saved = ()
    for it in tl.static_range(iters):
        group = it * slots + group_local
        addr = source + group * 32 + lane * 4
        a = tl.load(addr).to(tl.float32)
        b = tl.load(addr + 1).to(tl.float32)
        c = tl.load(addr + 2).to(tl.float32)
        d = tl.load(addr + 3).to(tl.float32)
        ss += a * a + b * b + c * c + d * d
        saved += ((a, b, c, d),)
    total = tl.sum(tl.sum(ss, axis=1), axis=0)
    inv = tl.rsqrt(total / float(K) + EPS)
    for it in tl.static_range(iters):
        group = it * slots + group_local
        off = group * 32 + lane * 4
        waddr = weight + off
        a, b, c, d = saved[it]
        wa = tl.load(waddr).to(tl.float32) + WEIGHT_BIAS
        wb = tl.load(waddr + 1).to(tl.float32) + WEIGHT_BIAS
        wc = tl.load(waddr + 2).to(tl.float32) + WEIGHT_BIAS
        wd = tl.load(waddr + 3).to(tl.float32) + WEIGHT_BIAS
        if FP32_SCALE_MUL:
            na = (a * inv * wa).to(tl.bfloat16)
            nb = (b * inv * wb).to(tl.bfloat16)
            nc = (c * inv * wc).to(tl.bfloat16)
            nd = (d * inv * wd).to(tl.bfloat16)
        else:
            na = ((a * inv).to(tl.bfloat16) * wa.to(tl.bfloat16)).to(tl.bfloat16)
            nb = ((b * inv).to(tl.bfloat16) * wb.to(tl.bfloat16)).to(tl.bfloat16)
            nc = ((c * inv).to(tl.bfloat16) * wc.to(tl.bfloat16)).to(tl.bfloat16)
            nd = ((d * inv).to(tl.bfloat16) * wd.to(tl.bfloat16)).to(tl.bfloat16)
        if STORE_NORM:
            tl.store(norm_out + off, na)
            tl.store(norm_out + off + 1, nb)
            tl.store(norm_out + off + 2, nc)
            tl.store(norm_out + off + 3, nd)
        a, b, c, d = na.to(tl.float32), nb.to(tl.float32), nc.to(tl.float32), nd.to(tl.float32)
        word, scale, slot = _iq4_quantize_four(a, b, c, d, lane, EXACT_DIV)
        tl.store(packed_out + group * 8 + slot, word)
        tl.store(scales_out + group + lane * 0, scale, lane == 0)


@triton.jit
def add_rms_norm_q8_1_row(
    source,
    addend,
    weight,
    packed_out,
    scales_out,
    res_out,
    K: tl.constexpr,
    EPS: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    FP32_SCALE_MUL: tl.constexpr,
    WARPS: tl.constexpr,
    EXACT_DIV: tl.constexpr = False,
    norm_out=None,
    STORE_NORM: tl.constexpr = False,
):
    """Single-CTA fused residual add + RMSNorm + IQ4-ordered Q8_1 quantization."""
    tl.static_assert(K % (WARPS * 128) == 0)
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    slots: tl.constexpr = 4 * WARPS
    iters: tl.constexpr = (K // 32) // slots
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    ss = tle.gpu.set_layout(tl.full((slots, 8), 0.0, tl.float32), layout)
    saved = ()
    for it in tl.static_range(iters):
        group = it * slots + group_local
        off = group * 32 + lane * 4
        ra = (tl.load(source + off) + tl.load(addend + off)).to(tl.bfloat16)
        rb = (tl.load(source + off + 1) + tl.load(addend + off + 1)).to(tl.bfloat16)
        rc = (tl.load(source + off + 2) + tl.load(addend + off + 2)).to(tl.bfloat16)
        rd = (tl.load(source + off + 3) + tl.load(addend + off + 3)).to(tl.bfloat16)
        tl.store(res_out + off, ra)
        tl.store(res_out + off + 1, rb)
        tl.store(res_out + off + 2, rc)
        tl.store(res_out + off + 3, rd)
        a, b, c, d = ra.to(tl.float32), rb.to(tl.float32), rc.to(tl.float32), rd.to(tl.float32)
        ss += a * a + b * b + c * c + d * d
        saved += ((a, b, c, d),)
    total = tl.sum(tl.sum(ss, axis=1), axis=0)
    inv = tl.rsqrt(total / float(K) + EPS)
    for it in tl.static_range(iters):
        group = it * slots + group_local
        off = group * 32 + lane * 4
        waddr = weight + off
        a, b, c, d = saved[it]
        wa = tl.load(waddr).to(tl.float32) + WEIGHT_BIAS
        wb = tl.load(waddr + 1).to(tl.float32) + WEIGHT_BIAS
        wc = tl.load(waddr + 2).to(tl.float32) + WEIGHT_BIAS
        wd = tl.load(waddr + 3).to(tl.float32) + WEIGHT_BIAS
        if FP32_SCALE_MUL:
            na = (a * inv * wa).to(tl.bfloat16)
            nb = (b * inv * wb).to(tl.bfloat16)
            nc = (c * inv * wc).to(tl.bfloat16)
            nd = (d * inv * wd).to(tl.bfloat16)
        else:
            na = ((a * inv).to(tl.bfloat16) * wa.to(tl.bfloat16)).to(tl.bfloat16)
            nb = ((b * inv).to(tl.bfloat16) * wb.to(tl.bfloat16)).to(tl.bfloat16)
            nc = ((c * inv).to(tl.bfloat16) * wc.to(tl.bfloat16)).to(tl.bfloat16)
            nd = ((d * inv).to(tl.bfloat16) * wd.to(tl.bfloat16)).to(tl.bfloat16)
        if STORE_NORM:
            tl.store(norm_out + off, na)
            tl.store(norm_out + off + 1, nb)
            tl.store(norm_out + off + 2, nc)
            tl.store(norm_out + off + 3, nd)
        a, b, c, d = na.to(tl.float32), nb.to(tl.float32), nc.to(tl.float32), nd.to(tl.float32)
        word, scale, slot = _iq4_quantize_four(a, b, c, d, lane, EXACT_DIV)
        tl.store(packed_out + group * 8 + slot, word)
        tl.store(scales_out + group + lane * 0, scale, lane == 0)


@triton.jit
def iq4_xs_dp4a_q8_rows(
    packed,
    scales,
    weight,
    destination,
    K: tl.constexpr,
    TILE: tl.constexpr,
    WARPS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = True,
):
    """Zero-SMEM warp-per-row IQ4_XS DP4A projection over pre-quantized Q8_1 packets."""
    tl.static_assert(K > 0 and K % 512 == 0)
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

    pending = _iq4_fetch_pair(weight, row_base, lane, 0, blocks, ALIGNMENT, True)
    for row in tl.static_range(rows):
        row_id = row_base + row
        accum = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)
        compensation = accum
        for pair in tl.range(pairs, loop_unroll_factor=4 if K <= 6144 else 1):
            s0, s1, w0, w1 = pending
            if pair + 1 < pairs:
                pending = _iq4_fetch_pair(weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
            elif row + 1 < rows:
                pending = _iq4_fetch_pair(weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
            group = (pair * 2 + (lane >> 4)) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_global_q8_half(packed, group, part & 1)
            act_scale = tl.load(scales + group)
            dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
            if SIMT_K128_ORDER:
                k128 = _iq4_fold_k128(dot, (weight_scale, act_scale))
                for first_lane in tl.static_range(0, 32, 8):
                    accum, compensation = _iq4_accumulate(
                        accum, compensation, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                    )
            else:
                accum += weight_scale * (dot.to(tl.float32) * act_scale)
        if not SIMT_K128_ORDER:
            for shift in tl.static_range(5):
                accum += _iq4_xor(accum, 16 >> shift)
        tl.store(destination + row_id + lane * 0, accum, lane == 0)


@triton.jit
def iq4_xs_dp4a_q8_glu_rows(
    packed,
    scales,
    gate_weight,
    up_weight,
    destination,
    K: tl.constexpr,
    TILE: tl.constexpr,
    WARPS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = True,
):
    """Zero-SMEM paired Gate+Up IQ4_XS DP4A projection with fused BF16 SwiGLU epilogue."""
    tl.static_assert(K > 0 and K % 512 == 0)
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

    pending_g = _iq4_fetch_pair(gate_weight, row_base, lane, 0, blocks, ALIGNMENT, True)
    pending_u = _iq4_fetch_pair(up_weight, row_base, lane, 0, blocks, ALIGNMENT, True)
    for row in tl.static_range(rows):
        row_id = row_base + row
        acc_g = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)
        comp_g = acc_g
        acc_u = acc_g
        comp_u = acc_g
        for pair in tl.range(pairs, loop_unroll_factor=2 if K <= 6144 else 1):
            gs0, gs1, gw0, gw1 = pending_g
            us0, us1, uw0, uw1 = pending_u
            if pair + 1 < pairs:
                pending_g = _iq4_fetch_pair(gate_weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
                pending_u = _iq4_fetch_pair(up_weight, row_id, lane, pair + 1, blocks, ALIGNMENT, True)
            elif row + 1 < rows:
                pending_g = _iq4_fetch_pair(gate_weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
                pending_u = _iq4_fetch_pair(up_weight, row_id + 1, lane, 0, blocks, ALIGNMENT, True)
            group = (pair * 2 + (lane >> 4)) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_global_q8_half(packed, group, part & 1)
            act_scale = tl.load(scales + group)
            dot_g, ws_g = _iq4_dot_half(gs0, gs1, gw0, gw1, part >> 1, x0, x1, x2, x3, tables)
            dot_u, ws_u = _iq4_dot_half(us0, us1, uw0, uw1, part >> 1, x0, x1, x2, x3, tables)
            if SIMT_K128_ORDER:
                kg = _iq4_fold_k128(dot_g, (ws_g, act_scale))
                ku = _iq4_fold_k128(dot_u, (ws_u, act_scale))
                for first_lane in tl.static_range(0, 32, 8):
                    acc_g, comp_g = _iq4_accumulate(
                        acc_g, comp_g, _iq4_broadcast(kg, first_lane), K // 128 >= 32,
                    )
                    acc_u, comp_u = _iq4_accumulate(
                        acc_u, comp_u, _iq4_broadcast(ku, first_lane), K // 128 >= 32,
                    )
            else:
                acc_g += ws_g * (dot_g.to(tl.float32) * act_scale)
                acc_u += ws_u * (dot_u.to(tl.float32) * act_scale)
        if not SIMT_K128_ORDER:
            for shift in tl.static_range(5):
                acc_g += _iq4_xor(acc_g, 16 >> shift)
                acc_u += _iq4_xor(acc_u, 16 >> shift)
        g_bf = acc_g.to(tl.bfloat16).to(tl.float32)
        u_bf = acc_u.to(tl.bfloat16)
        out = ((g_bf * tl.sigmoid(g_bf)).to(tl.bfloat16) * u_bf).to(tl.bfloat16)
        tl.store(destination + row_id + lane * 0, out, lane == 0)
