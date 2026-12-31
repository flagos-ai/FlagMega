# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed IQ4_XS activation and weight arithmetic."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _flagmega_iq4_v2_dp4a
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.exact_packets import (
    _flagmega_iq4_v2_fp32_pair,
    _flagmega_iq4_v2_q8_parameters_subwarp,
    _flagmega_iq4_v2_shfl_idx_reg,
    _flagmega_iq4_v2_write,
    _flagmega_iq4_v2_xor,
)


@triton.jit
def _flagmega_iq4_v2_q8_parameters(maximum):
    safe_max = tl.where(maximum > 0.0, maximum, 1.0)
    inverse = tl.div_rn(127.0, safe_max)
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    return inverse, scale


@triton.jit
def _flagmega_iq4_v2_quantize_word(
    source,
    group,
    lane,
    WIDE_SOURCE: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    ROUND_TO_EVEN: tl.constexpr,
):
    address = source + group * 32 + lane * 4
    if WIDE_SOURCE:
        a, b, c, d = tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l",
            [address],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )
    else:
        a, b, c, d = tl.load(address), tl.load(address + 1), tl.load(address + 2), tl.load(address + 3)
    maximum = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
    for shift in tl.static_range(3):
        maximum = tl.maximum(maximum, _flagmega_iq4_v2_xor(maximum, 4 >> shift))
    if EXACT_DIV:
        inverse, scale = _flagmega_iq4_v2_q8_parameters_subwarp(maximum, lane, 1)
        leader = (group & 3) * 8
        inverse = _flagmega_iq4_v2_shfl_idx_reg(inverse, leader)
        scale = _flagmega_iq4_v2_shfl_idx_reg(scale, leader)
    else:
        # Refine 127 / maximum, then correct maximum / 127 against that inverse.
        inverse, scale = tl.inline_asm_elementwise(
            """{
            .reg .f32 m, d, inv, neg, error;
            .reg .pred positive;
            setp.gt.f32 positive, $2, 0f00000000;
            selp.f32 m, $2, 0f3f800000, positive;
            mul.rn.f32 d, m, 0f3c010204;
            rcp.approx.ftz.f32 inv, d;
            neg.f32 neg, m;
            fma.rn.f32 error, neg, inv, 0f42fe0000;
            mul.rn.f32 error, error, 0f3c010204;
            fma.rn.f32 inv, inv, error, inv;
            neg.f32 neg, inv;
            fma.rn.f32 error, neg, d, 0f3f800000;
            fma.rn.f32 d, d, error, d;
            selp.f32 $1, d, 0f00000000, positive;
            mov.f32 $0, inv;
            }""",
            "=f,=f,f",
            [maximum],
            dtype=(tl.float32, tl.float32),
            is_pure=True,
            pack=1,
        )
    if ROUND_TO_EVEN:
        rounding: tl.constexpr = """
            cvt.rni.s32.f32 q0, x0;
            cvt.rni.s32.f32 q1, x1;
            cvt.rni.s32.f32 q2, x2;
            cvt.rni.s32.f32 q3, x3;
        """
    else:
        # Add a signed half with truncation to match C roundf at ties.
        rounding: tl.constexpr = """
            mov.b32 bits, x0; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
            mov.b32 bias, bits; add.rz.f32 x0, x0, bias; cvt.rzi.s32.f32 q0, x0;
            mov.b32 bits, x1; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
            mov.b32 bias, bits; add.rz.f32 x1, x1, bias; cvt.rzi.s32.f32 q1, x1;
            mov.b32 bits, x2; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
            mov.b32 bias, bits; add.rz.f32 x2, x2, bias; cvt.rzi.s32.f32 q2, x2;
            mov.b32 bits, x3; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
            mov.b32 bias, bits; add.rz.f32 x3, x3, bias; cvt.rzi.s32.f32 q3, x3;
        """
    word = tl.inline_asm_elementwise(
        """{
        .reg .f32 x<4>, bias;
        .reg .b32 bits, q<4>;
        mul.rn.f32 x0, $1, $5;
        mul.rn.f32 x1, $2, $5;
        mul.rn.f32 x2, $3, $5;
        mul.rn.f32 x3, $4, $5;
        """
        + rounding
        + """
        prmt.b32 q0, q0, q1, 0x0040;
        prmt.b32 q2, q2, q3, 0x0040;
        prmt.b32 $0, q0, q2, 0x5410;
        }""",
        "=r,f,f,f,f,f",
        [a, b, c, d, inverse],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )
    # Place the corresponding low and high IQ4 nibbles' activation words
    # together, so each consumer lane reads four consecutive words.
    slot = ((lane & 2) << 1) | ((lane & 4) >> 1) | (lane & 1)
    return word, scale, slot


@triton.jit
def _flagmega_iq4_v2_quantize(
    source,
    packed,
    scales,
    GROUPS: tl.constexpr,
    WARPS: tl.constexpr,
    WIDE_SOURCE: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    ROUND_TO_EVEN: tl.constexpr,
):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    groups_per_cta: tl.constexpr = 4 * WARPS
    group_offset = tle.gpu.set_layout(tl.arange(0, groups_per_cta), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    for start in tl.static_range(0, GROUPS, groups_per_cta):
        group = start + group_offset
        word, scale, slot = _flagmega_iq4_v2_quantize_word(source, group, lane, WIDE_SOURCE, EXACT_DIV, ROUND_TO_EVEN)
        other = _flagmega_iq4_v2_xor(word, 1)
        tl.inline_asm_elementwise(
            """{ .reg .pred p; setp.ne.u32 p, $4, 0;
            @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
            "=r,l,r,r,r",
            [packed + group * 8 + slot, word, other, ((lane & 1) == 0).to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
        tl.inline_asm_elementwise(
            """{ .reg .pred p; setp.ne.u32 p, $3, 0;
            @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
            "=r,l,r,r",
            [scales + group, scale.to(tl.uint32, bitcast=True), (lane == 0).to(tl.int32)],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _flagmega_iq4_v2_packets(word, t0, t1, t2, t3):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel, idx, lo, hi, a, b;
        shr.u32 idx, $2, 16;
        and.b32 sel, $2, 0x88888888; shr.u32 sel, sel, 1; or.b32 sel, sel, 0x32103210;
        and.b32 lo, $2, 0x7777; prmt.b32 lo, $3, $4, lo;
        and.b32 hi, $2, 0x7777; prmt.b32 hi, $5, $6, hi;
        prmt.b32 a, lo, hi, sel;
        shr.u32 sel, sel, 16;
        and.b32 lo, idx, 0x7777; prmt.b32 lo, $3, $4, lo;
        and.b32 hi, idx, 0x7777; prmt.b32 hi, $5, $6, hi;
        prmt.b32 b, lo, hi, sel;
        prmt.b32 $0, a, b, 0x6420; prmt.b32 $1, a, b, 0x7531;
        }""",
        "=r,=r,r,r,r,r,r",
        [word, t0, t1, t2, t3],
        dtype=(tl.int32, tl.int32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_step(weights, part, x0, x1, x2, x3, act_scale, tables):
    s0, s1, w0, w1 = weights
    group = part >> 1
    delta = s0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    low = (s1 >> (group * 4)) & 15
    high = (s0 >> (16 + group * 2)) & 3
    scale = (low | (high << 4)).to(tl.int32) - 32
    q0, q2 = _flagmega_iq4_v2_packets(w0, tables[0], tables[1], tables[2], tables[3])
    q1, q3 = _flagmega_iq4_v2_packets(w1, tables[0], tables[1], tables[2], tables[3])
    dot = _flagmega_iq4_v2_dp4a(q0, x0, 0)
    dot = _flagmega_iq4_v2_dp4a(q1, x1, dot)
    dot = _flagmega_iq4_v2_dp4a(q2, x2, dot)
    dot = _flagmega_iq4_v2_dp4a(q3, x3, dot)
    dot += _flagmega_iq4_v2_xor(dot, 1)
    return (delta * scale.to(tl.float32)) * (dot.to(tl.float32) * act_scale)


@triton.jit
def _flagmega_iq4_v2_codes(ptr):
    return tl.inline_asm_elementwise(
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        [ptr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_rows(
    weight,
    destination,
    gate,
    row_start,
    lane,
    packed,
    scales,
    weights,
    N: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    WITH_GATES: tl.constexpr,
    CACHE: tl.constexpr,
):
    pairs: tl.constexpr = K // 512
    part = lane & 15
    tables = (0xBFAD9881, 0xF6EADDCF, 0x26190D01, 0x71594535)
    row_base = (row_start * (K // 256) + (lane >> 4)) * 136
    for row in tl.static_range(ROWS):
        accum = tl.full((), 0.0, tl.float32)
        for pair in tl.static_range(pairs):
            if pair + 1 < pairs:
                offset = row_base + (row * (K // 256) + 2 * (pair + 1)) * 136
                next_weights = _flagmega_iq4_v2_fp32_pair(weight, offset, lane, ALIGNMENT, CACHE)
            elif row + 1 < ROWS:
                offset = row_base + (row + 1) * (K // 256) * 136
                next_weights = _flagmega_iq4_v2_fp32_pair(weight, offset, lane, ALIGNMENT, CACHE)
            group = pair * 16 + (lane >> 4) * 8 + (part >> 1)
            x0, x1, x2, x3 = _flagmega_iq4_v2_codes(packed + group * 8 + (part & 1) * 4)
            act_scale = tl.load(scales + group)
            score = _flagmega_iq4_v2_step(weights, part, x0, x1, x2, x3, act_scale, tables)
            score += _flagmega_iq4_v2_xor(score, 4)
            k128 = score + _flagmega_iq4_v2_xor(score, 2)
            # Add the four K128 sums in increasing K order.
            accum += _flagmega_iq4_v2_shfl_idx_reg(k128, 0)
            accum += _flagmega_iq4_v2_shfl_idx_reg(k128, 8)
            accum += _flagmega_iq4_v2_shfl_idx_reg(k128, 16)
            accum += _flagmega_iq4_v2_shfl_idx_reg(k128, 24)
            if pair + 1 < pairs or row + 1 < ROWS:
                weights = next_weights
        _flagmega_iq4_v2_write(destination + row_start + row, gate, accum, lane == 0, N, WITH_GATES)


@triton.jit
def _flagmega_iq4_xs_dp4a_v2(
    source,
    weight,
    destination,
    gate,
    output_row,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    WARPS: tl.constexpr,
    ALIGNMENT: tl.constexpr,
    WIDE_SOURCE: tl.constexpr,
    WITH_GATES: tl.constexpr,
    CACHE: tl.constexpr = ".nc",
    EXACT_DIV: tl.constexpr = False,
    ROUND_TO_EVEN: tl.constexpr = False,
):
    """Quantize one activation row per CTA, then assign each warp whole output rows."""
    tl.static_assert(K == 4096 and TILE % WARPS == 0 and (K // 32) % (4 * WARPS) == 0)
    groups: tl.constexpr = K // 32
    rows: tl.constexpr = TILE // WARPS
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    row_start = output_row + warp * rows
    offset = (row_start * (K // 256) + (lane >> 4)) * 136
    weights = _flagmega_iq4_v2_fp32_pair(weight, offset, lane, ALIGNMENT, CACHE)

    codes = tle.gpu.alloc((groups * 8,), tl.uint32, nv_mma_shared_layout=False)
    scale_storage = tle.gpu.alloc((groups,), tl.float32, nv_mma_shared_layout=False)
    packed = tle.gpu.local_ptr(codes, (0,))
    scales = tle.gpu.local_ptr(scale_storage, (0,))
    _flagmega_iq4_v2_quantize(source, packed, scales, groups, WARPS, WIDE_SOURCE, EXACT_DIV, ROUND_TO_EVEN)
    tl.debug_barrier()
    _flagmega_iq4_v2_rows(
        weight,
        destination,
        gate,
        row_start,
        lane,
        packed,
        scales,
        weights,
        N,
        K,
        rows,
        ALIGNMENT,
        WITH_GATES,
        CACHE,
    )
