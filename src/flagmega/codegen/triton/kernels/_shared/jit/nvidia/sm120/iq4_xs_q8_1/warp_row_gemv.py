# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-row IQ4_XS by Q8_1 warp-row projection."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def _threads(NUM_WARPS: tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [NUM_WARPS, 1], [1, 0])
    return gpu.set_layout(tl.arange(0, NUM_WARPS * 32).reshape(NUM_WARPS, 32), E)

@triton.jit
def _warp_sum(x, INTEGER: tl.constexpr):
    if INTEGER:
        opcode: tl.constexpr = "add.s32"
        constraint: tl.constexpr = "r"
    else:
        opcode: tl.constexpr = "add.rn.f32"
        constraint: tl.constexpr = "f"
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 v, peer;
        mov.b32 v, $1;
        shfl.sync.bfly.b32 peer,v,16,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,8,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,4,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,2,31,-1; """ + opcode + """ v,v,peer;
        shfl.sync.bfly.b32 peer,v,1,31,-1; """ + opcode + """ $0,v,peer;
        }""",
        constraints="=" + constraint + "," + constraint, args=[x],
        dtype=x.dtype, is_pure=False, pack=1)

@triton.jit
def q8_prepare_warp_row(X, Q, K: tl.constexpr, NUM_WARPS: tl.constexpr = 8,
                        ROWS: tl.constexpr = 1):
    tl.static_assert(K % 32 == 0)
    thread = _threads(NUM_WARPS)
    group = tl.program_id(0) * NUM_WARPS + thread // 32
    lane = thread % 32
    for row in tl.static_range(ROWS):
        x = tl.load(X + row * K + group * 32 + lane, group < K // 32, 0).to(tl.float32)
        d, q = tl.inline_asm_elementwise(
            """{
            .reg .f32 a, p, d, inv, v;
            .reg .b32 signed_half;
            .reg .s32 q;
            .reg .pred nonzero;
            abs.ftz.f32 a,$2;
            shfl.sync.bfly.b32 p,a,16,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,8,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,4,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,2,31,-1; max.ftz.f32 a,a,p;
            shfl.sync.bfly.b32 p,a,1,31,-1; max.ftz.f32 a,a,p;
            mul.rn.ftz.f32 d,a,0f3c010204;
            setp.ne.f32 nonzero,a,0f00000000;
            mov.s32 q,0;
            @nonzero rcp.approx.ftz.f32 inv,d;
            @nonzero mul.rn.ftz.f32 v,$2,inv;
            @nonzero and.b32 signed_half,v,0x80000000;
            @nonzero or.b32 signed_half,signed_half,0x3f000000;
            @nonzero add.rz.ftz.f32 v,v,signed_half;
            @nonzero cvt.rzi.ftz.s32.f32 q,v;
            max.s32 q,q,-127; min.s32 q,q,127;
            mov.f32 $0,d; mov.s32 $1,q;
            }""", constraints="=f,=r,f", args=[x], dtype=(tl.float32, tl.int32),
            is_pure=False, pack=1)
        sum_q = _warp_sum(q, True)
        header = tl.inline_asm_elementwise(
            "{ .reg .f32 s; cvt.rn.f32.s32 s,$2; mul.rn.ftz.f32 s,$1,s;"
            " cvt.rn.f16x2.f32 $0,s,$1; }",
            constraints="=r,f,r", args=[d, sum_q], dtype=tl.uint32, is_pure=True, pack=1)
        record = row * (K // 32) + group
        tl.store(Q + record * 36 + 4 + lane, q.to(tl.uint8), group < K // 32)
        tl.store(Q.to(tl.pointer_type(tl.uint32)) + record * 9, header,
                 (group < K // 32) & (lane == 0))

@triton.jit
def _load_weight(pointer, active, CACHE_MODE: tl.constexpr):
    if CACHE_MODE == 4 and active is None:
        return tl.inline_asm_elementwise(
            "ld.global.nc.L1::no_allocate.u64 $0,[$1];", "=l,l", [pointer], tl.uint64, True, 1)
    if CACHE_MODE == 1 or CACHE_MODE == 4:
        return tl.load(pointer, active, None if active is None else 0, eviction_policy="evict_first")
    if CACHE_MODE == 2:
        return tl.load(pointer, active, None if active is None else 0, cache_modifier=".cg")
    return tl.load(pointer, active, None if active is None else 0)

@triton.jit
def _weights(w, base, group, active, ROWS_PER_WARP: tl.constexpr,
             STRIDE: tl.constexpr, CACHE_MODE: tl.constexpr):
    h0 = _load_weight(w + base, active, CACHE_MODE)
    p00 = _load_weight(w + base + 1 + 2 * group, active, CACHE_MODE)
    p01 = _load_weight(w + base + 2 + 2 * group, active, CACHE_MODE)
    if ROWS_PER_WARP == 2:
        base1 = base + STRIDE
        h1 = _load_weight(w + base1, active, CACHE_MODE)
        p10 = _load_weight(w + base1 + 1 + 2 * group, active, CACHE_MODE)
        p11 = _load_weight(w + base1 + 2 + 2 * group, active, CACHE_MODE)
        return (h0, p00, p01), (h1, p10, p11)
    else:
        return (h0, p00, p01), ()

@triton.jit
def _dot_word(word, qlo, qhi, acc, t0, t1, t2, t3):
    # A 32-bit packet has eight codes. PRMT selects the nonlinear byte
    # values and separates the low/high nibble streams before the two dots.
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 sel,idx,m0,m1,lo,hi,a,b;
        .reg .s32 dot;
        shr.u32 idx,$1,16;
        and.b32 sel,$1,0x88888888; shr.u32 sel,sel,1; or.b32 sel,sel,0x32103210;
        and.b32 m0,$1,0x7777;
        prmt.b32 lo,$5,$6,m0; prmt.b32 hi,$7,$8,m0;
        prmt.b32 a,lo,hi,sel;
        shr.u32 sel,sel,16;
        and.b32 m1,idx,0x7777;
        prmt.b32 lo,$5,$6,m1; prmt.b32 hi,$7,$8,m1;
        prmt.b32 b,lo,hi,sel;
        prmt.b32 lo,a,b,0x6420; prmt.b32 hi,a,b,0x7531;
        dp4a.s32.s32 dot,lo,$2,$4;
        dp4a.s32.s32 $0,hi,$3,dot;
        }""", constraints="=r,r,r,r,r,r,r,r,r",
        args=[word, qlo, qhi, acc, t0, t1, t2, t3],
        dtype=tl.int32, is_pure=True, pack=1)

@triton.jit
def _accumulate(acc, weights, dq, qlo, qhi, group, t0, t1, t2, t3):
    header, p0, p1 = weights
    words = (p0.to(tl.uint32), (p0 >> 32).to(tl.uint32),
             p1.to(tl.uint32), (p1 >> 32).to(tl.uint32))
    dot = tl.full(acc.shape, 0, tl.int32)
    for j in tl.static_range(4):
        dot = _dot_word(words[j], qlo[j], qhi[j], dot, t0, t1, t2, t3)
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 h, s, low, high;
        .reg .b16 dw, dx;
        .reg .f32 wf, xf, z;
        .reg .s32 dot;
        mov.b64 {h,s},$1;
        bfe.u32 low,s,$2,4; bfe.u32 high,h,$3,2;
        shl.b32 high,high,4; or.b32 low,low,high;
        sub.s32 low,low,32; mul.lo.s32 dot,low,$4;
        cvt.u16.u32 dw,h; cvt.u16.u32 dx,$5;
        cvt.f32.f16 wf,dw; cvt.f32.f16 xf,dx;
        mul.rn.f32 wf,wf,xf;
        cvt.rn.f32.s32 z,dot;
        fma.rn.f32 $0,z,wf,$6;
        }""", constraints="=f,l,r,r,r,r,f",
        args=[header, group * 4, 16 + group * 2, dot, dq, acc],
        dtype=tl.float32, is_pure=True, pack=1)

@triton.jit
def iq4_q8_gemv_warp_row(Q, W, Y, Z, N: tl.constexpr, K: tl.constexpr,
                        MODE: tl.constexpr, OUT_FP32: tl.constexpr,
                        NUM_WARPS: tl.constexpr, ROWS_PER_WARP: tl.constexpr,
                        CACHE_MODE: tl.constexpr, PIPELINED: tl.constexpr, HEAD_DIM: tl.constexpr = 256):
    tl.static_assert(K % 1024 == 0 and N > 0)
    tl.static_assert(MODE == 0 or (MODE == 2 and N % (2 * HEAD_DIM) == 0 and not OUT_FP32))
    tl.static_assert(ROWS_PER_WARP == 1 or (ROWS_PER_WARP == 2 and N % 2 == 0))
    STRIDE: tl.constexpr = K // 256 * 17
    thread = _threads(NUM_WARPS)
    lane = thread % 32
    group = lane % 8
    row = (tl.program_id(0) * NUM_WARPS + thread // 32) * ROWS_PER_WARP
    active = row < N if N % (NUM_WARPS * ROWS_PER_WARP) else tl.full(row.shape, True, tl.int1)
    weight_mask = None if CACHE_MODE == 4 and N % (NUM_WARPS * ROWS_PER_WARP) == 0 else active
    w = W.to(tl.pointer_type(tl.uint64))
    q = Q.to(tl.pointer_type(tl.uint32))
    base = row.to(tl.int64) * STRIDE + lane // 8 * 17
    qb = lane * 9
    t0, t1, t2, t3 = 0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535
    acc0 = tl.full(row.shape, 0., tl.float32)
    acc1 = tl.full(row.shape, 0., tl.float32)
    if PIPELINED:
        weights0, weights1 = _weights(w, base, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
    for step in tl.static_range(K // 1024):
        if PIPELINED:
            current0, current1 = weights0, weights1
            if step + 1 < K // 1024:
                weights0, weights1 = _weights(w, base + 68, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
        else:
            current0, current1 = _weights(w, base, group, weight_mask, ROWS_PER_WARP, STRIDE, CACHE_MODE)
        dq = tl.load(q + qb)
        qlo = (tl.load(q + qb + 1), tl.load(q + qb + 2), tl.load(q + qb + 3), tl.load(q + qb + 4))
        qhi = (tl.load(q + qb + 5), tl.load(q + qb + 6), tl.load(q + qb + 7), tl.load(q + qb + 8))
        acc0 = _accumulate(acc0, current0, dq, qlo, qhi, group, t0, t1, t2, t3)
        if ROWS_PER_WARP == 2:
            acc1 = _accumulate(acc1, current1, dq, qlo, qhi, group, t0, t1, t2, t3)
        base += 68
        qb += 288
    acc0 = _warp_sum(acc0, False)
    if ROWS_PER_WARP == 2:
        acc1 = _warp_sum(acc1, False)
    if MODE == 2:
        dest = tl.where(row % (2 * HEAD_DIM) < HEAD_DIM, Y, Z)
        index = row // (2 * HEAD_DIM) * HEAD_DIM + row % HEAD_DIM
    else:
        dest, index = Y, row
    store = active & (lane == 0)
    if ROWS_PER_WARP == 2 and not OUT_FP32:
        packed = tl.inline_asm_elementwise(
            "cvt.rn.bf16x2.f32 $0,$2,$1;", constraints="=r,f,f", args=[acc0, acc1],
            dtype=tl.uint32, is_pure=True, pack=1)
        tl.store(dest.to(tl.pointer_type(tl.uint32)) + index // 2, packed, store)
    else:
        tl.store(dest + index, acc0, store)
        if ROWS_PER_WARP == 2:
            tl.store(dest + index + 1, acc1, store)
