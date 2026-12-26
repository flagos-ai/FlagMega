# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized packet and warp arithmetic used by routed projections."""

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.kernels._shared.jit.nvidia.common.dp4a import dp4a
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.common import E as WARP_ROWS
from flagmega.codegen.triton.kernels._shared.jit.nvidia.sm120.iq4_xs_q8_1.common import packets as iq4_codes


@tr.jit
def warp_coords():
    row = tl.broadcast_to(tl.arange(0, 4)[:, None], (4, 32))
    lane = tl.broadcast_to(tl.arange(0, 32)[None, :], (4, 32))
    return gpu.set_layout(row, WARP_ROWS), gpu.set_layout(lane, WARP_ROWS)

@tr.jit
def warp_add(value, delta, FTZ: tl.constexpr):
    if FTZ:
        mode: tl.constexpr = "add.rn.ftz.f32"
    else:
        mode: tl.constexpr = "add.rn.f32"
    return tl.inline_asm_elementwise(
        "{ .reg .b32 peer; shfl.sync.bfly.b32 peer,$1,$2,31,-1; " + mode + " $0,$1,peer; }",
        constraints="=f,f,r", args=[value, delta], dtype=tl.float32, is_pure=False, pack=1,
    )

@tr.jit
def store_q8_1_cuda_v1(x, Q, packet_index, lane):
    maximum = tl.abs(x)
    sum_x = x
    for i in tl.static_range(5):
        delta = 16 >> i
        maximum = tl.inline_asm_elementwise(
            "{ .reg .b32 peer; shfl.sync.bfly.b32 peer,$1,$2,31,-1; max.ftz.f32 $0,$1,peer; }",
            constraints="=f,f,r", args=[maximum, delta], dtype=tl.float32, is_pure=False, pack=1,
        )
        sum_x = warp_add(sum_x, delta, True)

    # Inputs are qualified for finite FP32 and finite FP16 contract headers.
    d, q = tl.inline_asm_elementwise(
        """{
        .reg .pred zero; .reg .f32 d,r,y,t;
        .reg .b32 bits,half; .reg .s32 q;
        setp.eq.ftz.f32 zero,$2,0f00000000;
        mov.b32 d,0; mov.s32 q,0;
        @zero bra DONE;
        mul.rn.ftz.f32 d,$2,0f3c010204;
        rcp.approx.ftz.f32 r,d;
        mul.rn.ftz.f32 y,r,$3;
        mov.b32 bits,y;
        and.b32 half,bits,0x80000000;
        or.b32 half,half,0x3f000000;
        add.rz.ftz.f32 t,y,half;
        cvt.rzi.ftz.s32.f32 q,t;
        DONE: mov.b32 $0,d; mov.s32 $1,q;
        }""",
        constraints="=f,=r,f,f", args=[maximum, x], dtype=(tl.float32, tl.int32),
        is_pure=True, pack=1,
    )
    offset = 36 * packet_index.to(tl.int64)
    header = tl.inline_asm_elementwise(
        "cvt.rn.f16x2.f32 $0,$2,$1;", constraints="=r,f,f", args=[d, sum_x],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    tl.store(Q.to(tl.pointer_type(tl.uint32)) + offset // 4, header, lane == 0)
    tl.store(Q + offset + 4 + lane, q.to(tl.uint8))

@tr.jit
def hidden_q8_cuda_v1(X, Q):
    warp, lane = warp_coords()
    group = 4 * tl.program_id(0).to(tl.int64) + warp
    x = gpu.set_layout(tl.load(X + 32 * group + lane), WARP_ROWS)
    store_q8_1_cuda_v1(x, Q, group, lane)

@tr.jit
def swiglu_cuda_fast(gate, up):
    # NVCC --use_fast_math lowers expf(-g) to EX2 with a scaled argument,
    # then uses a fast divide for g / (1 + expf(-g)).
    return tl.inline_asm_elementwise(
        """{
        .reg .f32 arg,e,den,s;
        mul.rn.ftz.f32 arg,$1,0fBFB8AA3B;
        ex2.approx.ftz.f32 e,arg;
        add.rn.ftz.f32 den,e,0f3F800000;
        div.approx.ftz.f32 s,$1,den;
        mul.rn.ftz.f32 $0,s,$2;
        }""",
        constraints="=f,f,f", args=[gate, up], dtype=tl.float32, is_pure=True, pack=1,
    )

@tr.jit
def swiglu_q8_cuda_v1(GateUp, Q, TOP_K: tl.constexpr = 8, INTERMEDIATE_DIM: tl.constexpr = 512):
    warp, lane = warp_coords()
    route = tl.program_id(1).to(tl.int64)
    group = 4 * tl.program_id(0).to(tl.int64) + warp
    pos = route * INTERMEDIATE_DIM + group * 32 + lane
    gate = gpu.set_layout(tl.load(GateUp + pos), WARP_ROWS)
    up = gpu.set_layout(tl.load(GateUp + TOP_K * INTERMEDIATE_DIM + pos), WARP_ROWS)
    store_q8_1_cuda_v1(swiglu_cuda_fast(gate, up), Q, route * (INTERMEDIATE_DIM // 32) + group, lane)

@tr.jit
def half_scale(ptr, active):
    bits = tl.load(ptr.to(tl.pointer_type(tl.uint16)), active, 0)
    return bits.to(tl.float16, bitcast=True).to(tl.float32)

@tr.jit
def u32(ptr, active):
    return tl.load(ptr.to(tl.pointer_type(tl.uint32)), active, 0)

@tr.jit
def b2_word(ptr, active):
    """A word at a naturally aligned halfword address, wholly in one block."""
    first = tl.load(ptr.to(tl.pointer_type(tl.uint16)), active, 0).to(tl.uint32)
    second = tl.load((ptr + 2).to(tl.pointer_type(tl.uint16)), active, 0).to(tl.uint32)
    return first | (second << 16)

@tr.jit
def iq3_signed(mag, sign):
    # Space four sign bits seven extra bits apart, then replicate their MSBs.
    sign_bytes = (sign & 15) * 0x10204080
    mask = tl.inline_asm_elementwise(
        "prmt.b32 $0,$1,0,0xba98;", constraints="=r,r", args=[sign_bytes],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    # No carry between bytes because all magnitudes are nonzero.
    return (mag ^ mask) + (mask & 0x01010101)

@tr.jit
def group_integer(W, X, g, LUT, active, FORMAT: tl.constexpr):
    g64 = g.to(tl.int64)
    integer = gpu.set_layout(tl.full((4, 32), 0, tl.int32), WARP_ROWS)
    if FORMAT == 21:
        qlo = W + 2 + 8 * g64
        qhi = tl.load(W + 66 + g64, active, 0).to(tl.uint32)
        signs = b2_word(W + 74 + 4 * g64, active)
        for pair in tl.static_range(0, 2):
            indices = b2_word(qlo + 4 * pair, active)
            for i in tl.static_range(4):
                quad = pair * 4 + i
                index = ((indices >> (8 * i)) & 255) | (((qhi >> quad) & 1) << 8)
                mag = tl.load(LUT + index, active, 0)
                w = iq3_signed(mag, signs >> (4 * quad))
                integer = dp4a(w, u32(X + 4 * quad, active), integer)
        scale_byte = tl.load(W + 106 + g64 // 2, active, 0).to(tl.int32)
        scale = 1 + 2 * ((scale_byte >> (4 * (g % 2))) & 15)
        return integer * scale
    elif FORMAT == 23:
        for j in tl.static_range(4):
            packed = u32(W + 8 + 16 * g64 + 4 * j, active)
            lo, hi = iq4_codes(packed)
            integer = dp4a(lo, u32(X + 4 * j, active), integer)
            integer = dp4a(hi, u32(X + 16 + 4 * j, active), integer)
        scales_l = u32(W + 4, active)
        scales_h = u32(W, active) >> 16
        scale = (((scales_l >> (4 * g)) & 15) | (((scales_h >> (2 * g)) & 3) << 4)).to(tl.int32) - 32
        return integer * scale
    else:
        tl.static_assert(FORMAT == 14)
        out = integer
        for half in tl.static_range(2):
            acc = integer
            for j in tl.static_range(4):
                start = 16 * half + 4 * j
                lo = b2_word(W + 64 * (g64 // 4) + 32 * (g64 % 2) + start, active)
                hi = b2_word(W + 128 + 32 * (g64 // 4) + start, active)
                lo = (lo >> (4 * ((g % 4) // 2))) & 0x0F0F0F0F
                hi = ((hi >> (2 * (g % 4))) & 0x03030303) << 4
                signed = (((lo | hi) | 0x80808080) - 0x20202020) ^ 0x80808080
                acc = dp4a(signed, u32(X + start, active), acc)
            sptr = (W + 192 + 2 * g64 + half).to(tl.pointer_type(tl.int8))
            scale = tl.load(sptr, active, 0).to(tl.int32)
            out += acc * scale
        return out

@tr.jit
def packet_group(W, Q, idx, LUT, active, FORMAT: tl.constexpr):
    if FORMAT == 21:
        block_bytes: tl.constexpr = 110
    elif FORMAT == 23:
        block_bytes: tl.constexpr = 136
    else:
        tl.static_assert(FORMAT == 14)
        block_bytes: tl.constexpr = 210
    block = W + (idx // 8).to(tl.int64) * block_bytes
    packet = Q + idx.to(tl.int64) * 36
    return (
        group_integer(block, packet + 4, idx % 8, LUT, active, FORMAT),
        half_scale(block + (208 if FORMAT == 14 else 0), active),
        half_scale(packet, active),
    )

@tr.jit
def group_product(W, Q, idx, LUT, active, FORMAT: tl.constexpr):
    integer, dw, dx = packet_group(W, Q, idx, LUT, active, FORMAT)
    return mul_rn(mul_rn(dw, dx), integer.to(tl.float32))

@tr.jit
def mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )

@tr.jit
def add_rn(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0,$1,$2;", constraints="=f,f,f", args=[a, b],
        dtype=tl.float32, is_pure=True, pack=1,
    )
