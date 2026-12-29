# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IQ4_XS packet quantization and DP4A row projections."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a as _iq4_dp4a


@triton.jit
def iq4_xs_packets(word):
    t0 = tl.full((), 0xbfad9881, tl.uint32)
    t1 = tl.full((), 0xf6eaddcf, tl.uint32)
    t2 = tl.full((), 0x26190d01, tl.uint32)
    t3 = tl.full((), 0x71594535, tl.uint32)
    a,b = tl.inline_asm_elementwise('''{
.reg .b32 sel,idx,lo,hi,t0,t1;
shr.u32 idx,$2,16;
and.b32 sel,$2,0x88888888; shr.u32 sel,sel,1; or.b32 sel,sel,0x32103210;
and.b32 lo,$2,0x7777; prmt.b32 lo,$3,$4,lo;
and.b32 hi,$2,0x7777; prmt.b32 hi,$5,$6,hi;
prmt.b32 t0,lo,hi,sel;
shr.u32 sel,sel,16;
and.b32 lo,idx,0x7777; prmt.b32 lo,$3,$4,lo;
and.b32 hi,idx,0x7777; prmt.b32 hi,$5,$6,hi;
prmt.b32 t1,lo,hi,sel;
prmt.b32 $0,t0,t1,0x6420; prmt.b32 $1,t0,t1,0x7531;
}''', constraints='=r,=r,r,r,r,r,r',args=[word,t0,t1,t2,t3],dtype=(tl.int32,tl.int32),is_pure=True,pack=1)
    return a, b


@triton.jit
def packets_cached_tables(word):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    return iq4_xs_packets(gpu.set_layout(word, layout))


@triton.jit
def _iq4_xor(value, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, delta], dtype=value.dtype, is_pure=True, pack=1,
    )

@triton.jit
def _iq4_broadcast(value, lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [value, lane], dtype=value.dtype, is_pure=True, pack=1,
    )

@triton.jit
def _iq4_quantize_four(a, b, c, d, lane, EXACT_DIV: tl.constexpr = True):
    maximum = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(c), tl.abs(d)))
    for shift in tl.static_range(3):
        maximum = tl.maximum(maximum, _iq4_xor(maximum, 4 >> shift))
    if EXACT_DIV:
        safe_max = tl.where(maximum > 0.0, maximum, 1.0)
        inverse = tl.div_rn(127.0, safe_max)
        scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    else:
        # Refine the inverse against 127 directly. Correct the rounded scale
        # against the resulting inverse to preserve the FP32 Q8_1 scale.
        inverse, scale = tl.inline_asm_elementwise(
            """{
            .reg .f32 m, d, inv, neg, error;
            .reg .pred z;
            setp.eq.f32 z, $2, 0f00000000;
            selp.f32 m, 0f3f800000, $2, z;
            mul.rn.f32 d, m, 0f3c010204;
            rcp.approx.ftz.f32 inv, d;
            neg.f32 neg, m;
            fma.rn.f32 error, neg, inv, 0f42fe0000;
            mul.rn.f32 error, error, 0f3c010204;
            fma.rn.f32 inv, inv, error, inv;
            neg.f32 neg, inv;
            fma.rn.f32 error, neg, d, 0f3f800000;
            fma.rn.f32 d, d, error, d;
            selp.f32 $1, 0f00000000, d, z;
            mov.f32 $0, inv;
            }""",
            "=f,=f,f", [maximum], dtype=(tl.float32, tl.float32), is_pure=True, pack=1,
        )
    word = tl.inline_asm_elementwise(
        """{
        .reg .f32 x<4>, bias;
        .reg .b32 bits, q<4>;
        mul.rn.f32 x0, $1, $5;
        mul.rn.f32 x1, $2, $5;
        mul.rn.f32 x2, $3, $5;
        mul.rn.f32 x3, $4, $5;
        mov.b32 bits, x0; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x0, x0, bias; cvt.rzi.s32.f32 q0, x0;
        mov.b32 bits, x1; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x1, x1, bias; cvt.rzi.s32.f32 q1, x1;
        mov.b32 bits, x2; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x2, x2, bias; cvt.rzi.s32.f32 q2, x2;
        mov.b32 bits, x3; lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits; add.rz.f32 x3, x3, bias; cvt.rzi.s32.f32 q3, x3;
        prmt.b32 q0, q0, q1, 0x0040;
        prmt.b32 q2, q2, q3, 0x0040;
        prmt.b32 $0, q0, q2, 0x5410;
        }""",
        "=r,f,f,f,f,f", [a, b, c, d, inverse], dtype=tl.uint32, is_pure=True, pack=1,
    )
    # Place the corresponding low and high IQ4 nibbles' activation words
    # together, so each consumer lane reads four consecutive words.
    slot = ((lane & 2) << 1) | ((lane & 4) >> 1) | (lane & 1)
    return word, scale, slot


@triton.jit
def _iq4_quantize_word(source, group, lane, K: tl.constexpr, WIDE_SOURCE: tl.constexpr,
                       active, EXACT_DIV: tl.constexpr = True):
    address = source + group * 32 + lane * 4
    if WIDE_SOURCE:
        address = source + tl.where(active, group, 0) * 32 + lane * 4
        a, b, c, d = tl.inline_asm_elementwise(
            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
            [address], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    else:
        a = tl.load(address, active, 0).to(tl.float32)
        b = tl.load(address + 1, active, 0).to(tl.float32)
        c = tl.load(address + 2, active, 0).to(tl.float32)
        d = tl.load(address + 3, active, 0).to(tl.float32)
    return _iq4_quantize_four(a, b, c, d, lane, EXACT_DIV)

@triton.jit
def _iq4_quantize(source, packed, scales, first, GROUPS: tl.constexpr, WARPS: tl.constexpr,
                  K: tl.constexpr, WIDE_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr = True,
                  LOCAL_STORE: tl.constexpr = False):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [WARPS, 1], [1, 0])
    slots: tl.constexpr = max(GROUPS, 4 * WARPS)
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, layout))[:, None]
    group = first + group_local
    valid = (group_local < GROUPS) & (group < K // 32)
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, layout))[None, :]
    word, scale, slot = _iq4_quantize_word(source, group, lane, K, WIDE_SOURCE, valid, EXACT_DIV)
    other = _iq4_xor(word, 1)
    store_group = group_local if LOCAL_STORE else group
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [packed + store_group * 8 + slot, word, other, (valid & ((lane & 1) == 0)).to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    tl.store(scales + store_group + lane * 0, scale, valid & (lane == 0))

@triton.jit
def _iq4_load_pair(weight, offset, active, ALIGNMENT: tl.constexpr):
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
def _iq4_packets(word, t0, t1, t2, t3):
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
        "=r,=r,r,r,r,r,r", [word, t0, t1, t2, t3], dtype=(tl.int32, tl.int32), is_pure=True, pack=1,
    )

@triton.jit
def _iq4_step(weight, offset, part, active, x0, x1, x2, x3, tables, ALIGNMENT: tl.constexpr):
    s0, s1 = _iq4_load_pair(weight, offset, active, ALIGNMENT)
    w0, w1 = _iq4_load_pair(weight, offset + 8 + part * 8, active, ALIGNMENT)
    return _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)

@triton.jit
def _iq4_dot_half(s0, s1, w0, w1, group, x0, x1, x2, x3, tables):
    delta = s0.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    low = (s1 >> (group * 4)) & 15
    high = (s0 >> (16 + group * 2)) & 3
    scale = (low | (high << 4)).to(tl.int32) - 32
    q0, q2 = _iq4_packets(w0, tables[0], tables[1], tables[2], tables[3])
    q1, q3 = _iq4_packets(w1, tables[0], tables[1], tables[2], tables[3])
    dot = _iq4_dp4a(q0, x0, 0)
    dot = _iq4_dp4a(q1, x1, dot)
    dot = _iq4_dp4a(q2, x2, dot)
    dot = _iq4_dp4a(q3, x3, dot)
    return dot, delta * scale.to(tl.float32)


@triton.jit
def _iq4_accumulate(accum, compensation, term, COMPENSATE: tl.constexpr):
    if COMPENSATE:
        corrected = term - compensation
        updated = accum + corrected
        compensation = (updated - accum) - corrected
        accum = updated
    else:
        accum += term
    return accum, compensation
