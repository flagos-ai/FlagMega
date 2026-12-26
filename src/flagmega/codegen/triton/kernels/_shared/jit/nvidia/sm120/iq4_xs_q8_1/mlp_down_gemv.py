# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare Q8_1 activations and launch IQ4_XS down projection for one row."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def _lanes(WARPS: tl.constexpr, E: tl.constexpr):
    w = gpu.set_layout(tl.broadcast_to(tl.arange(0, WARPS)[:, None], (WARPS, 32)), E)
    lane_index = gpu.set_layout(tl.broadcast_to(tl.arange(0, 32)[None, :], (WARPS, 32)), E)
    return w, lane_index

@triton.jit
def q8_prepare_mlp_down(X, Q, K: tl.constexpr, WARPS_PER_CTA: tl.constexpr,
                        GROUPS_PER_WARP: tl.constexpr, ROWS: tl.constexpr = 1,
                        PACKED_STORE: tl.constexpr = True):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS_PER_CTA, 1], [1, 0])
    w, lane_index = _lanes(WARPS_PER_CTA, E)
    for i in tl.static_range(GROUPS_PER_WARP):
        group = tl.program_id(0) * WARPS_PER_CTA * GROUPS_PER_WARP + w + i * WARPS_PER_CTA
        active = group < ROWS * (K // 32)
        x = tl.load(X + group * 32 + lane_index, active, 0).to(tl.float32)
        a = tl.abs(x)
        if ROWS > 1:
            a = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    .reg .f32 value;
                    mov.b32 value,$1;
                    shfl.sync.bfly.b32 b,value,16,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,8,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,4,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,2,31,0xffffffff;
                    max.ftz.f32 value,value,b;
                    shfl.sync.bfly.b32 b,value,1,31,0xffffffff;
                    max.ftz.f32 $0,value,b;
                }""", "=f,f", [a], tl.float32, False, 1)
        else:
            for j in tl.static_range(5):
                a = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
                    max.ftz.f32 $0,$1,b;
                }""", "=f,f,r", [a, 16 >> j], tl.float32, False, 1)
        if ROWS > 1:
            # Use exact division only for lanes where reciprocal rounding can
            # change the byte. Skip the division sequence for the whole warp
            # when every lane is clear of the half-integer boundary.
            q, d = tl.inline_asm_elementwise("""{
                .reg .f32 d, inv, v, dist;
                .reg .s32 q;
                .reg .pred near_tie, any_tie, zero;
                mul.rn.f32 d,$3,0f3c010204;
                rcp.approx.ftz.f32 inv,d;
                mul.rn.f32 v,$2,inv;
                cvt.rmi.f32.f32 dist,v;
                sub.rn.f32 dist,v,dist;
                sub.rn.f32 dist,dist,0f3f000000;
                abs.f32 dist,dist;
                setp.ltu.f32 near_tie,dist,0f38000000;
                vote.sync.any.pred any_tie,near_tie,0xffffffff;
                @!any_tie bra.uni SKIP_DIV_${:uid};
                @near_tie div.rn.f32 v,$2,d;
                SKIP_DIV_${:uid}:
                cvt.rni.s32.f32 q,v;
                max.s32 q,q,-127;
                min.s32 q,q,127;
                setp.eq.f32 zero,d,0f00000000;
                selp.s32 $0,0,q,zero;
                mov.f32 $1,d;
            }""", "=r,=f,f,f", [x, a], (tl.int32, tl.float32), False, 1)
        else:
            d = a * (1.0 / 127.0)
            inv = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0,$1;", "=f,f", [d], tl.float32, True, 1)
            v = x * inv
            # Approximate reciprocal can cross an RN-even half-integer boundary.
            # Correct these rare cases using the FP32 division reference.
            near_tie = tl.abs(v - tl.floor(v) - 0.5) < 0.00003125
            v = tl.where(near_tie, tl.div_rn(x, d), v)
            v = tl.where(a == 0, 0., v)
            q = tl.inline_asm_elementwise("cvt.rni.s32.f32 $0,$1;", "=r,f", [v], tl.int32, True, 1)
            q = tl.maximum(-127, tl.minimum(127, q))
        total = q
        if ROWS > 1:
            total = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    .reg .s32 value;
                    mov.b32 value,$1;
                    shfl.sync.bfly.b32 b,value,16,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,8,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,4,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,2,31,0xffffffff;
                    add.s32 value,value,b;
                    shfl.sync.bfly.b32 b,value,1,31,0xffffffff;
                    add.s32 $0,value,b;
                }""", "=r,r", [total], tl.int32, False, 1)
        else:
            for j in tl.static_range(5):
                total = tl.inline_asm_elementwise("""{
                    .reg .b32 b;
                    shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
                    add.s32 $0,$1,b;
                }""", "=r,r,r", [total, 16 >> j], tl.int32, False, 1)
        header = tl.inline_asm_elementwise("cvt.rn.f16x2.f32 $0,$1,$2;", "=r,f,f",
                                           [d * total.to(tl.float32), d], tl.uint32, True, 1)
        if ROWS > 1 and not PACKED_STORE:
            qp = Q.to(tl.pointer_type(tl.uint32)) + 9 * group
            tl.store(qp, header, active & (lane_index == 0))
            tl.store(Q + group * 36 + 4 + lane_index, q.to(tl.uint8), active)
        else:
            packet = tl.inline_asm_elementwise("""{
            .reg .b32 b,c,e;
            shfl.sync.bfly.b32 b,$1,1,31,0xffffffff;
            prmt.b32 c,$1,b,0x0040;
            shfl.sync.bfly.b32 e,c,2,31,0xffffffff;
            prmt.b32 $0,c,e,0x5410;
        }""", "=r,r", [q], tl.uint32, False, 1)
            qp = Q.to(tl.pointer_type(tl.uint32)) + 9 * group
            tl.store(qp, header, active & (lane_index == 0))
            tl.store(qp + 1 + lane_index // 4, packet, active & (lane_index % 4 == 0))

@triton.jit
def _load_pair(ptr, active, PTX: tl.constexpr, MASK: tl.constexpr):
    if PTX and not MASK:
        lo, hi = tl.inline_asm_elementwise(
            "ld.global.nc.L1::evict_first.L2::256B.v2.u32 {$0,$1},[$2];",
            "=r,=r,l", [ptr], (tl.uint32, tl.uint32), True, 1)
    else:
        if MASK:
            word = tl.load(ptr, active, 0, eviction_policy="evict_first")
        else:
            word = tl.load(ptr, eviction_policy="evict_first")
        lo, hi = word.to(tl.uint32), (word >> 32).to(tl.uint32)
    return lo, hi

@triton.jit
def _dot_word(word, q0, q1, acc, c0, c1, c2, c3):
    return tl.inline_asm_elementwise("""{
        .reg .b32 m0,m1,sel,lo,hi,t0,t1,a,b;
        and.b32 m0,$1,0x77777777;
        shr.u32 m1,m0,16;
        and.b32 sel,$1,0x88888888;
        shr.u32 sel,sel,1;
        or.b32 sel,sel,0x32103210;
        prmt.b32 lo,$5,$6,m0;
        prmt.b32 hi,$7,$8,m0;
        prmt.b32 t0,lo,hi,sel;
        shr.u32 sel,sel,16;
        prmt.b32 lo,$5,$6,m1;
        prmt.b32 hi,$7,$8,m1;
        prmt.b32 t1,lo,hi,sel;
        prmt.b32 a,t0,t1,0x6420;
        prmt.b32 b,t0,t1,0x7531;
        dp4a.s32.s32 a,a,$2,$4;
        dp4a.s32.s32 $0,b,$3,a;
    }""", "=r,r,r,r,r,r,r,r,r", [word,q0,q1,acc,c0,c1,c2,c3],
        tl.int32, True, 1)

@triton.jit
def _half_low(h):
    return h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

@triton.jit
def _group(W, Q, row, blk, g, acc, active, K: tl.constexpr,
           PTX: tl.constexpr, MASK: tl.constexpr, ROWS: tl.constexpr):
    qptr = Q.to(tl.pointer_type(tl.uint32)) + (blk * 8 + g) * 9
    if MASK:
        dx = _half_low(tl.load(qptr, active, 0, eviction_policy="evict_last"))
    else:
        dx = _half_low(tl.load(qptr, eviction_policy="evict_last"))
    q0, q1 = (), ()
    for j in tl.static_range(4):
        if MASK:
            q0 += (tl.load(qptr+1+j, active, 0, eviction_policy="evict_last"),)
            q1 += (tl.load(qptr+5+j, active, 0, eviction_policy="evict_last"),)
        else:
            q0 += (tl.load(qptr+1+j, eviction_policy="evict_last"),)
            q1 += (tl.load(qptr+5+j, eviction_policy="evict_last"),)
    result = ()
    for r in tl.static_range(ROWS):
        wp = W.to(tl.pointer_type(tl.uint64)) + (row.to(tl.int64) + r) * (K // 256 * 17) + blk * 17
        h, s = _load_pair(wp, active, PTX, MASK)
        a, b = _load_pair(wp+1+2*g, active, PTX, MASK)
        c, d = _load_pair(wp+2+2*g, active, PTX, MASK)
        scale = (((s >> (4*g)) & 15) | (((h >> (16+2*g)) & 3) << 4)).to(tl.int32)-32
        dw = _half_low(h)
        words = (a,b,c,d)
        dot = tl.full((), 0, tl.int32)
        for j in tl.static_range(4):
            dot = _dot_word(words[j], q0[j], q1[j], dot,
                            0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
        result += (tl.fma((dot*scale).to(tl.float32), dw*dx, acc[r]),)
    return result

@triton.jit
def _warp_sum(p):
    for j in tl.static_range(5):
        p = tl.inline_asm_elementwise("""{
            .reg .b32 b;
            shfl.sync.bfly.b32 b,$1,$2,31,0xffffffff;
            add.rn.f32 $0,$1,b;
        }""", "=f,f,r", [p,16>>j], tl.float32, False, 1)
    return p

@triton.jit
def iq4_xs_q8_mlp_down(Q, W, R, Y, N: tl.constexpr, K: tl.constexpr,
                       HAS_RESIDUAL: tl.constexpr, WARPS_PER_CTA: tl.constexpr,
                       ROWS_PER_WARP: tl.constexpr, UNROLL: tl.constexpr,
                       USE_PTX_LD256: tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS_PER_CTA, 1], [1, 0])
    tl.static_assert(K % 1024 == 0 and N % (WARPS_PER_CTA * ROWS_PER_WARP) == 0)
    w,lane_index = _lanes(WARPS_PER_CTA, E)
    row = (tl.program_id(0)*WARPS_PER_CTA + w)*ROWS_PER_WARP
    acc = ()
    for _r in tl.static_range(ROWS_PER_WARP):
        acc += (gpu.set_layout(tl.full((WARPS_PER_CTA,32),0.,tl.float32), E),)
    for i in tl.range(0,K//1024,loop_unroll_factor=UNROLL):
        acc = _group(W,Q,row,lane_index//8+4*i,lane_index%8,acc,True,K,USE_PTX_LD256,False,ROWS_PER_WARP)
    for r in tl.static_range(ROWS_PER_WARP):
        p = _warp_sum(acc[r])
        if HAS_RESIDUAL:
            p += tl.load(R+row+r,lane_index==0,0).to(tl.float32)
        tl.store(Y+row+r,p,lane_index==0)

@triton.jit
def iq4_xs_q8_mlp_down_4w(Q,W,R,Y,N:tl.constexpr,K:tl.constexpr,
                          HAS_RESIDUAL:tl.constexpr, WARPS_PER_CTA:tl.constexpr,
                          ROWS_PER_WARP:tl.constexpr, UNROLL:tl.constexpr,
                          USE_PTX_LD256:tl.constexpr):
    E: tl.constexpr = gpu.BlockEncoding([1,1],[1,32],[4,1],[1,0])
    w,lane_index = _lanes(4,E)
    row = tl.program_id(0)
    acc = (gpu.set_layout(tl.full((4,32),0.,tl.float32),E),)
    for i in tl.range(0,K//4096,loop_unroll_factor=UNROLL):
        acc = _group(W,Q,row,w*4+lane_index//8+i*16,lane_index%8,acc,True,K,USE_PTX_LD256,False,1)
    blk = w*4+lane_index//8+(K//4096)*16
    acc = _group(W,Q,row,blk,lane_index%8,acc,blk<K//256,K,False,True,1)
    p = tl.sum(tl.sum(acc[0],1),0)
    if HAS_RESIDUAL:
        p += tl.load(R+row).to(tl.float32)
    tl.store(Y+row,p)
