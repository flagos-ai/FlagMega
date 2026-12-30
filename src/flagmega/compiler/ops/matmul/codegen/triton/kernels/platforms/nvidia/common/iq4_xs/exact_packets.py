# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed IQ4_XS activation and weight arithmetic."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _flagmega_iq4_v2_store_activation(ptr, value):
    tl.inline_asm_elementwise(
        "st.shared.b32 [$1], $2; mov.u32 $0, 0;", "=r,l,r",
        [ptr, value.to(tl.uint32, bitcast=True)], dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_shfl_idx_reg(value, src_lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [value.to(tl.uint32, bitcast=True), src_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)


@triton.jit
def _flagmega_iq4_v2_q8_parameters_subwarp(maximum, lane, PACK: tl.constexpr):
    # Each leader carries the maximum for one stripe of this subwarp.
    safe_max = tl.where(maximum > 0.0, maximum, 1.0)
    inverse, scale = tl.inline_asm_elementwise(
        """{
        .reg .pred leader;
        .reg .f32 inverse, scale;
        .reg .b32 sublane;
        and.b32 sublane, $3, 7;
        setp.lt.u32 leader, sublane, $4;
        @leader div.rn.f32 inverse, 0f42fe0000, $2;
        @leader div.rn.f32 scale, 0f3f800000, inverse;
        mov.f32 $0, inverse;
        mov.f32 $1, scale;
        }""",
        "=f,=f,f,r,r", [safe_max, lane, PACK], dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
    )
    return inverse, tl.where(maximum > 0.0, scale, 0.0)


@triton.jit
def _flagmega_iq4_v2_load_activation_stripe(value, stripe, lane, VECTOR_SOURCE: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    ptr = value + group * 32 + sublane * 4
    if VECTOR_SOURCE:
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [ptr],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        x0 = tl.load(ptr).to(tl.float32)
        x1 = tl.load(ptr + 1).to(tl.float32)
        x2 = tl.load(ptr + 2).to(tl.float32)
        x3 = tl.load(ptr + 3).to(tl.float32)
    maximum = tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _flagmega_iq4_v2_xor(maximum, 4 >> step))
    return group, sublane, x0, x1, x2, x3, maximum


@triton.jit
def _flagmega_iq4_v2_store_x_deq_transposed(
    x_deq, group, sublane, x0, x1, x2, x3, inverse, scale,
):
    d0 = libdevice.round(x0 * inverse) * scale
    d1 = libdevice.round(x1 * inverse) * scale
    d2 = libdevice.round(x2 * inverse) * scale
    d3 = libdevice.round(x3 * inverse) * scale
    # Transpose into four-float vectors and swizzle across shared-memory banks.
    s = sublane >> 1
    tk0 = (sublane & 1) * 4
    gmask = group & 7
    base = x_deq + group * 32 + s
    _flagmega_iq4_v2_store_activation(base + ((tk0 + 0) ^ gmask) * 4, d0)
    _flagmega_iq4_v2_store_activation(base + ((tk0 + 1) ^ gmask) * 4, d1)
    _flagmega_iq4_v2_store_activation(base + ((tk0 + 2) ^ gmask) * 4, d2)
    _flagmega_iq4_v2_store_activation(base + ((tk0 + 3) ^ gmask) * 4, d3)


@triton.jit
def _flagmega_iq4_v2_decode_and_fma_one(ws, pa, pb, sel_byte, x0, x1, x2, x3, k128_acc, FIRST: tl.constexpr):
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
def _flagmega_iq4_v2_lookup_and_fma_one(ws, pa, pb, sel_byte, table, x0, x1, x2, x3, k128_acc, FIRST: tl.constexpr):
    # After selecting two bytes, each nibble indexes one of the 16 codebook
    # values duplicated in both half-warps. The shuffle uses only five index
    # bits, so shifting the nibble into place suffices.
    # Match the reference's first product and subsequent FMA order within K128.
    if FIRST:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 indices; .reg .b32 b; .reg .f32 wv, q;
            prmt.b32 indices, $2, $3, $4;
            shr.u32 b, indices, 8; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; mul.rn.f32 $0, wv, $7;
            shfl.sync.idx.b32 q, $5, indices, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $6,  $0;
            shr.u32 b, indices, 4; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $8, $0;
            shr.u32 b, indices, 12; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9, $0;
            }""",
            "=f,f,r,r,r,r,f,f,f,f",
            [ws, pa, pb, sel_byte, table.to(tl.uint32, bitcast=True), x0, x1, x2, x3],
            dtype=tl.float32, is_pure=True, pack=1,
        )
    else:
        return tl.inline_asm_elementwise(
            """{ .reg .b32 indices; .reg .b32 b; .reg .f32 wv, q;
            prmt.b32 indices, $2, $3, $4;
            shfl.sync.idx.b32 q, $5, indices, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $6, $10;
            shr.u32 b, indices, 8; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $7, $0;
            shr.u32 b, indices, 4; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $8, $0;
            shr.u32 b, indices, 12; shfl.sync.idx.b32 q, $5, b, 31, -1; mul.rn.f32 wv, $1, q; fma.rn.f32 $0, wv, $9, $0;
            }""",
            "=f,f,r,r,r,r,f,f,f,f,f",
            [ws, pa, pb, sel_byte, table.to(tl.uint32, bitcast=True), x0, x1, x2, x3, k128_acc],
            dtype=tl.float32, is_pure=True, pack=1,
        )


@triton.jit
def _flagmega_iq4_v2_write(output, gate, score, mask, N: tl.constexpr, WITH_GATES: tl.constexpr):
    if WITH_GATES:
        for i in tl.static_range(4):
            gated = tl.inline_asm_elementwise(
                "mul.rn.f32 $0, $1, $2;", "=f,f,f",
                [score, tl.load(gate + i)], dtype=tl.float32, is_pure=True, pack=1,
            )
            tl.store(output + i * N + tl.full(score.shape, 0, tl.int32), gated, mask)
    else:
        tl.store(output + tl.full(score.shape, 0, tl.int32), score, mask)


@triton.jit
def _flagmega_iq4_v2_load_pair(weight, offset, active, ALIGNMENT: tl.constexpr):
    if ALIGNMENT >= 8:
        word = tl.load(weight.to(tl.pointer_type(tl.uint64)) + offset // 8, active, 0)
        return word.to(tl.uint32), (word >> 32).to(tl.uint32)
    if ALIGNMENT >= 4:
        word = weight.to(tl.pointer_type(tl.uint32)) + offset // 4
        return tl.load(word, active, 0), tl.load(word + 1, active, 0)
    ptr = weight + offset
    lo = tl.full((), 0, tl.uint32)
    hi = tl.full((), 0, tl.uint32)
    for j in tl.static_range(4):
        lo |= tl.load(ptr + j, active, 0).to(tl.uint32) << (8 * j)
        hi |= tl.load(ptr + 4 + j, active, 0).to(tl.uint32) << (8 * j)
    return lo, hi


@triton.jit
def _flagmega_iq4_v2_xor(value, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, delta], dtype=value.dtype, is_pure=True, pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_fp32_pair(
    weight, offset, lane, ALIGNMENT: tl.constexpr, CACHE: tl.constexpr,
):
    payload = offset + 8 + (lane % 16) * 8
    if ALIGNMENT >= 8:
        a, b = tl.inline_asm_elementwise(
            "ld.global.nc.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [weight + offset],
            dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
        )
        c, d = tl.inline_asm_elementwise(
            "ld.global" + CACHE + ".v2.u32 {$0, $1}, [$2];", "=r,=r,l", [weight + payload],
            dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
        )
    else:
        a, b = _flagmega_iq4_v2_load_pair(weight, offset, True, ALIGNMENT)
        c, d = _flagmega_iq4_v2_load_pair(weight, payload, True, ALIGNMENT)
    return a, b, c, d
