# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantize activations and load paired expert weights."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.portable.routed_gate_up_packets import (
    _load_u64,
    _shuffle_xor,
)


@triton.jit
def _q8_1_reciprocal(maximum):
    # Keep the reciprocal seed normal for small FP32 groups.
    small = maximum < 7.888609052210118e-31
    factor = tl.where(small, 4294967296.0, 1.0)
    inverse, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 d, inv, neg_max, neg_inv, error;
        .reg .pred zero;
        mul.rn.f32 d, $2, 0f3c010204;
        setp.eq.f32 zero, $2, 0f00000000;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_max, $2;
        fma.rn.f32 error, neg_max, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        @zero mov.f32 inv, 0f00000000;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $0, inv;
        mov.f32 $1, d;
        }""",
        "=f,=f,f", [maximum * factor],
        dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
    )
    return inverse, scale * tl.where(small, 2.3283064365386963e-10, 1.0), factor

@triton.jit
def _q8_1_round(value, inverse):
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 y, bias;
        .reg .b32 bits;
        mul.rn.f32 y, $1, $2;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        }""",
        "=r,f,f", [value, inverse], dtype=tl.int32, is_pure=True, pack=1,
    )

@triton.jit
def _store_shared_word(pointer, word, active):
    # Keep the producer stores behind a single explicit CTA barrier.
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
        "=r,l,r,r", [pointer, word.to(tl.uint32, bitcast=True), active.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _load_x4(ptr, active, VECTOR_SOURCE: tl.constexpr, CACHE: tl.constexpr):
    if VECTOR_SOURCE:
        return tl.inline_asm_elementwise(
            f"""{{ .reg .pred p; setp.ne.u32 p, $5, 0;
            @!p mov.f32 $0, 0f00000000;
            @!p mov.f32 $1, 0f00000000;
            @!p mov.f32 $2, 0f00000000;
            @!p mov.f32 $3, 0f00000000;
            @p ld.global{CACHE}.v4.f32 {{$0, $1, $2, $3}}, [$4]; }}""",
            "=f,=f,=f,=f,l,r", [ptr, active.to(tl.int32)],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    return (tl.load(ptr, active, 0.).to(tl.float32), tl.load(ptr + 1, active, 0.).to(tl.float32),
            tl.load(ptr + 2, active, 0.).to(tl.float32), tl.load(ptr + 3, active, 0.).to(tl.float32))

@triton.jit
def _q8_parameters(maximum, EXACT_DIV: tl.constexpr):
    if EXACT_DIV:
        inverse = tl.div_rn(127., tl.where(maximum > 0., maximum, 1.))
        scale = tl.where(maximum > 0., tl.div_rn(1., inverse), 0.)
        return inverse, scale, tl.full((), 1., tl.float32)
    else:
        return _q8_1_reciprocal(maximum)

@triton.jit
def _pack_x4(values, inverse, factor, EXACT_DIV: tl.constexpr):
    x0, x1, x2, x3 = values
    if EXACT_DIV:
        q0 = libdevice.round(x0 * inverse).to(tl.int32)
        q1 = libdevice.round(x1 * inverse).to(tl.int32)
        q2 = libdevice.round(x2 * inverse).to(tl.int32)
        q3 = libdevice.round(x3 * inverse).to(tl.int32)
    else:
        q0 = _q8_1_round(x0 * factor, inverse)
        q1 = _q8_1_round(x1 * factor, inverse)
        q2 = _q8_1_round(x2 * factor, inverse)
        q3 = _q8_1_round(x3 * factor, inverse)
    return tl.inline_asm_elementwise(
        """{ .reg .b32 a, b;
        prmt.b32 a, $1, $2, 0x0040;
        prmt.b32 b, $3, $4, 0x0040;
        prmt.b32 $0, a, b, 0x5410; }""",
        "=r,r,r,r,r", [q0, q1, q2, q3], dtype=tl.uint32, is_pure=True, pack=1,
    )

@triton.jit
def _max_abs_x4(values):
    x0, x1, x2, x3 = values
    return tl.maximum(tl.maximum(tl.abs(x0), tl.abs(x1)), tl.maximum(tl.abs(x2), tl.abs(x3)))

@triton.jit
def _prepare_q8_1(value, codes, scales, stripe, lane, active,
                  BLOCKS: tl.constexpr, VECTOR_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    sublane = lane & 7
    group = stripe * 4 + (lane >> 3)
    values = _load_x4(value + group * 32 + sublane * 4, active, VECTOR_SOURCE, "")
    maximum = _max_abs_x4(values)
    for step in tl.static_range(3):
        maximum = tl.maximum(maximum, _shuffle_xor(maximum, 4 >> step))
    inverse, scale, factor = _q8_parameters(maximum, EXACT_DIV)
    packed = _pack_x4(values, inverse, factor, EXACT_DIV)
    _store_q8_packets(codes, scales, group, sublane, packed, scale, active, BLOCKS)

@triton.jit
def _store_q8_packets(codes, scales, group, sublane, packed, scale, active, BLOCKS: tl.constexpr):
    pair, group_in_pair, high = group >> 4, group & 15, sublane >> 2
    upper_offset = 64
    if BLOCKS % 2:
        upper_offset = tl.where(pair == BLOCKS // 2, 32, 64)
    # Consumer half-warps load contiguous uint64 packets for each K16 half.
    word = pair * 128 + high * upper_offset + (group_in_pair ^ (high * 4)) * 4 + (sublane & 2)
    following = _shuffle_xor(packed, 1)
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [codes + word, packed, following, (active & ((sublane & 1) == 0)).to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    _store_shared_word(scales + group, scale, active & (sublane == 0))

@triton.jit
def _direct_q8_packets(value, group, chunk, VECTOR_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    # Each lane owns eight values from each K16 half of its K32 group.
    ptr = value + group * 32 + chunk * 8
    active = tl.full((), True, tl.int1)
    x0 = _load_x4(ptr, active, VECTOR_SOURCE, ".nc")
    x1 = _load_x4(ptr + 4, active, VECTOR_SOURCE, ".nc")
    x2 = _load_x4(ptr + 16, active, VECTOR_SOURCE, ".nc")
    x3 = _load_x4(ptr + 20, active, VECTOR_SOURCE, ".nc")
    maximum = tl.maximum(tl.maximum(_max_abs_x4(x0), _max_abs_x4(x1)),
                         tl.maximum(_max_abs_x4(x2), _max_abs_x4(x3)))
    maximum = tl.maximum(maximum, _shuffle_xor(maximum, 1))
    inverse, scale, factor = _q8_parameters(maximum, EXACT_DIV)
    return (_pack_x4(x0, inverse, factor, EXACT_DIV), _pack_x4(x2, inverse, factor, EXACT_DIV),
            _pack_x4(x1, inverse, factor, EXACT_DIV), _pack_x4(x3, inverse, factor, EXACT_DIV), scale)

@triton.jit
def _load_weight_word(pointer, active, OFFSET: tl.constexpr, CACHE: tl.constexpr, PURE: tl.constexpr):
    return tl.inline_asm_elementwise(
        f"""{{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @!p mov.b32 $0, 0;
        @!p mov.b32 $1, 0;
        @p ld.global{CACHE}.v2.u32 {{$0, $1}}, [$2 + {OFFSET}]; }}""",
        "=r,=r,l,r", [pointer, active.to(tl.int32)],
        dtype=(tl.uint32, tl.uint32), is_pure=PURE, pack=1,
    )

@triton.jit
def _load_pair_weights(bases, active, OFFSET: tl.constexpr,
                       ALIGNED: tl.constexpr, CACHE: tl.constexpr, PURE: tl.constexpr):
    header, packets = bases
    if ALIGNED:
        d, sc = _load_weight_word(header, active, OFFSET, CACHE, PURE)
        lo, hi = _load_weight_word(packets, active, OFFSET, CACHE, PURE)
    else:
        # The second block of an odd tail pair does not have packed storage.
        offset = OFFSET - tl.where(active, 0, 136)
        d, sc = _load_u64(header + offset, 0, False)
        lo, hi = _load_u64(packets + offset, 0, False)
    return d, sc, lo, hi

@triton.jit
def _shuffle_from(value, lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,n", [value.to(tl.uint32, bitcast=True), lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)

@triton.jit
def _iq4_xs_packets_with_tables(word, t0, t1, t2, t3):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel, idx, lo, hi, p0, p1;
        shr.u32 idx, $2, 16;
        and.b32 sel, $2, 0x88888888;
        shr.u32 sel, sel, 1;
        or.b32 sel, sel, 0x32103210;
        and.b32 lo, $2, 0x7777;
        prmt.b32 hi, $5, $6, lo;
        prmt.b32 lo, $3, $4, lo;
        prmt.b32 p0, lo, hi, sel;
        shr.u32 sel, sel, 16;
        and.b32 lo, idx, 0x7777;
        prmt.b32 hi, $5, $6, lo;
        prmt.b32 lo, $3, $4, lo;
        prmt.b32 p1, lo, hi, sel;
        prmt.b32 $0, p0, p1, 0x6420;
        prmt.b32 $1, p0, p1, 0x7531;
        }""",
        "=r,=r,r,r,r,r,r", [word, t0, t1, t2, t3],
        dtype=(tl.int32, tl.int32), is_pure=True, pack=1,
    )

@triton.jit
def _accumulate_pair(weights, group, activation, acc, tables, FULL_PAIR: tl.constexpr):
    header, scales, w0, w1 = weights
    group = group & 7
    code = ((scales >> (4 * group)) & 15) | (((header >> (16 + 2 * group)) & 3) << 4)
    weight_scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    t0, t1, t2, t3 = tables
    lo0, hi0 = _iq4_xs_packets_with_tables(w0, t0, t1, t2, t3)
    lo1, hi1 = _iq4_xs_packets_with_tables(w1, t0, t1, t2, t3)
    x0, x1, x2, x3, x_scale = activation
    dot16 = tl.inline_asm_elementwise(
        """{
        .reg .s32 partial;
        dp4a.s32.s32 partial, $1, $5, 0;
        dp4a.s32.s32 partial, $2, $6, partial;
        dp4a.s32.s32 partial, $3, $7, partial;
        dp4a.s32.s32 $0, $4, $8, partial;
        }""",
        "=r,r,r,r,r,r,r,r,r",
        [lo0, hi0, lo1, hi1, x0, x1, x2, x3],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    dot_k32 = dot16 + _shuffle_xor(dot16, 1)
    score = (weight_scale * (code.to(tl.float32) - 32.)) * (dot_k32.to(tl.float32) * x_scale)
    return _fold_pair(score, acc, FULL_PAIR)

@triton.jit
def _fold_pair(score, acc, FULL_PAIR: tl.constexpr):
    # Lane zero accumulates the K128 stripes in increasing order.
    across = score + _shuffle_xor(score, 4)
    half = across + _shuffle_xor(across, 2)
    acc = (acc + half) + _shuffle_from(half, 8)
    if FULL_PAIR:
        acc = (acc + _shuffle_from(half, 16)) + _shuffle_from(half, 24)
    return acc

@triton.jit
def _shfl_idx_reg(value, src_lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;",
        "=r,r,r", [value.to(tl.uint32, bitcast=True), src_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)
