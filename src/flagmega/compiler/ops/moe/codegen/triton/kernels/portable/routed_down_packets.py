# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packet arithmetic and weight decoding for routed down projection."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import iq4_xs_packets


@triton.jit
def _pack_q8(code):
    return tl.inline_asm_elementwise(
        """{
        .reg .b32 other, pair;
        shfl.sync.bfly.b32 other, $1, 1, 31, -1;
        prmt.b32 pair, $1, other, 0x0040;
        shfl.sync.bfly.b32 other, pair, 2, 31, -1;
        prmt.b32 $0, pair, other, 0x5410;
        }""",
        "=r,r", [code], dtype=tl.uint32, is_pure=True, pack=1,
    )

@triton.jit
def _load_unaligned_word(base, CACHE: tl.constexpr):
    modifier: tl.constexpr = ".cg" if CACHE == 2 else ""
    eviction: tl.constexpr = "evict_first" if CACHE == 1 else ""
    return (tl.load(base, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32)
            | (tl.load(base + 1, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 8)
            | (tl.load(base + 2, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 16)
            | (tl.load(base + 3, cache_modifier=modifier, eviction_policy=eviction).to(tl.uint32) << 24))

@triton.jit
def _xor(value, delta: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;", "=r,r,n", [value.to(tl.uint32, bitcast=True), delta],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)

@triton.jit
def _idx(value, source_lane: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,n",
        [value.to(tl.uint32, bitcast=True), source_lane],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)

@triton.jit
def _exact_q8(x):
    maximum = tl.max(tl.abs(x), 1)[:, None]
    inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    return libdevice.round(x * inverse), scale

@triton.jit
def _quantize(x, Q5: tl.constexpr, EXACT_DIV: tl.constexpr):
    if EXACT_DIV:
        rounded, scale = _exact_q8(x)
        code = rounded.to(tl.int32)
    else:
        code, scale = _quantize_approx(x)
    if Q5:
        total = tl.sum(code, 1)[:, None].to(tl.float32)
        metadata = tl.inline_asm_elementwise(
            "cvt.rn.f16x2.f32 $0, $2, $1;", "=r,f,f", [scale, total * scale],
            dtype=tl.uint32, is_pure=True, pack=1,
        )
    else:
        metadata = scale.to(tl.uint32, bitcast=True)
    first = _pack_q8(code)
    return first, _xor(first, 4), metadata

@triton.jit
def _quantize_approx(x):
    return _quantize_approx_group(x, tl.max(tl.abs(x), 1)[:, None])

@triton.jit
def _quantize_approx_group(x, maximum):
    # Refine both reciprocals with FMA. Rescale tiny groups before taking
    # the reciprocal to keep the approximate instruction in its normal range.
    code, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 a, x, d, inv, neg_a, neg_inv, error, y, bias;
        .reg .b32 bits;
        .reg .pred zero, tiny;
        setp.eq.f32 zero, $3, 0f00000000;
        setp.lt.f32 tiny, $3, 0f30000000;
        mov.f32 a, $3;
        mov.f32 x, $2;
        @tiny mul.rn.f32 a, a, 0f4f800000;
        @tiny mul.rn.f32 x, x, 0f4f800000;
        mul.rn.f32 d, a, 0f3c010204;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_a, a;
        fma.rn.f32 error, neg_a, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        mul.rn.f32 y, x, inv;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        @tiny mul.rn.f32 d, d, 0f2f800000;
        @zero mov.b32 $0, 0;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $1, d;
        }""",
        "=r,=f,f,f", [x, maximum], dtype=(tl.int32, tl.float32), is_pure=True, pack=1,
    )
    return code, scale

@triton.jit
def _store_pair(ptr, first, second, mask):
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $4, 0;
        @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [ptr, first, second, mask.to(tl.int32)], dtype=tl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _load_shared_pair(pointer):
    return tl.inline_asm_elementwise(
        "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [pointer],
        dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
    )

@triton.jit
def _store_word(ptr, value, mask):
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
        "=r,l,r,r", [ptr, value.to(tl.uint32, bitcast=True), mask.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _pair(bank, offset, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    if ALIGNED:
        if CACHE == 1:
            return tl.inline_asm_elementwise(
                "ld.global.cs.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [bank + offset],
                dtype=(tl.uint32, tl.uint32), is_pure=True, pack=1,
            )
        modifier: tl.constexpr = ".cg" if CACHE == 2 else ""
        bits = tl.load(bank.to(tl.pointer_type(tl.uint64)) + offset // 8, cache_modifier=modifier)
        return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)
    base = bank + offset
    return _load_unaligned_word(base, CACHE), _load_unaligned_word(base + 4, CACHE)

@triton.jit
def _activation_pair(codes, group, part):
    bits = tl.load(codes + group * 4 + part)
    return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)

@triton.jit
def _dp4a(weight, value, acc):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [weight, value, acc],
        dtype=tl.int32, is_pure=True, pack=1,
    )

@triton.jit
def _half(bits):
    return bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

@triton.jit
def _iq4_lane(bank, offset, lane, block, codes, scales, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + lane * 8, ALIGNED, CACHE)
    group = lane // 2
    scale = (((scale_bits >> (group * 4)) & 15)
             | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.int32) - 32
    a0, a1 = _activation_pair(codes, block * 8 + group, lane % 2)
    b0, b1 = _activation_pair(codes, block * 8 + group, lane % 2 + 2)
    x0, y0 = iq4_xs_packets(first)
    x1, y1 = iq4_xs_packets(second)
    dot = _dp4a(y1, b1, _dp4a(x1, a1, _dp4a(y0, b0, _dp4a(x0, a0, 0))))
    dot += _xor(dot, 1)
    dx = tl.load(scales + block * 8 + group).to(tl.float32, bitcast=True)
    score = (dot * scale).to(tl.float32) * dx * _half(header)
    pair = score + _xor(score, 4)
    return pair + _xor(pair, 2)

@triton.jit
def _signed_byte(packet, byte):
    return tl.inline_asm_elementwise(
        "{ .reg .s32 q; bfe.s32 q, $1, $2, 8; cvt.rn.f32.s32 $0, q; }",
        "=f,r,r", [packet, tl.cast(byte * 8, tl.int32)], dtype=tl.float32, is_pure=True, pack=1,
    )

@triton.jit
def _iq4_fp32_lane(bank, offset, lane, block, activation, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + lane * 8, ALIGNED, CACHE)
    group = lane // 2
    scale = (((scale_bits >> (group * 4)) & 15)
             | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.float32) - 32.0
    delta = _half(header) * scale
    x0, y0 = iq4_xs_packets(first)
    x1, y1 = iq4_xs_packets(second)
    source = activation + block * 256 + group * 32 + lane % 2 * 8
    acc = tl.full((8, 32), 0., tl.float32) + 0. * delta
    for packet in tl.static_range(4):
        if packet == 0:
            word, start = x0, 0
        elif packet == 1:
            word, start = x1, 4
        elif packet == 2:
            word, start = y0, 16
        else:
            word, start = y1, 20
        for byte in tl.static_range(4):
            weight = delta * _signed_byte(word, byte)
            acc += weight * tl.load(source + start + byte)
    acc += _xor(acc, 4)
    acc += _xor(acc, 2)
    return acc + _xor(acc, 1)

@triton.jit
def _column_packet(word, lane):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, -1;", "=r,r,r",
        [word, lane.to(tl.int32)], dtype=word.dtype, is_pure=True, pack=1,
    )

@triton.jit
def _iq4_fp32_exact_lane(bank, offset, lane, block, activation, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    header, scale_bits = _pair(bank, offset, ALIGNED, CACHE)
    first, second = _pair(bank, offset + 8 + (lane % 16) * 8, ALIGNED, CACHE)
    column = lane % 8
    chunk = lane // 8
    source = activation + (block // 2 * 512 + chunk * 128 + (column ^ (chunk * 8)))
    acc = tl.full((8, 32), 0., tl.float32)
    # Each eight-lane group owns a K128 chunk. Match the SIMT column order:
    # seed with the second rounded product, fuse the first product, then
    # accumulate columns c+16 through c+120 in increasing order.
    for group_in_chunk in tl.static_range(4):
        group = chunk % 2 * 4 + group_in_chunk
        sc = (((scale_bits >> (group * 4)) & 15)
              | (((header >> (16 + group * 2)) & 3) << 4)).to(tl.float32) - 32.0
        delta = _half(header) * sc
        packet_lane = chunk * 8 + group_in_chunk * 2
        # Exchange the four-byte words before applying the codebook.
        word0 = tl.where(column < 4, _column_packet(first, packet_lane),
                         _column_packet(second, packet_lane))
        word1 = tl.where(column < 4, _column_packet(first, packet_lane + 1),
                         _column_packet(second, packet_lane + 1))
        low0, high0 = iq4_xs_packets(word0)
        low1, high1 = iq4_xs_packets(word1)
        # Load each lane's four columns with distinct shared-memory banks
        # across all four chunks. The same permutation is used at store.
        base = source + group_in_chunk * 32
        byte = column % 4
        w0 = delta * _signed_byte(low0, byte)
        w1 = delta * _signed_byte(low1, byte)
        a0 = tl.load(base)
        a1 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 8) ^ (chunk * 8)))
        a2 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 16) ^ (chunk * 8)))
        a3 = tl.load(activation + block // 2 * 512 + chunk * 128 + group_in_chunk * 32 + ((column + 24) ^ (chunk * 8)))
        if group_in_chunk == 0:
            acc = tl.fma(w0, a0, libdevice.mul_rn(w1, a1))
        else:
            acc = tl.fma(w0, a0, acc)
            acc = tl.fma(w1, a1, acc)
        acc = tl.fma(delta * _signed_byte(high0, byte), a2, acc)
        acc = tl.fma(delta * _signed_byte(high1, byte), a3, acc)
    acc += _xor(acc, 1)
    acc += _xor(acc, 4)
    return acc + _xor(acc, 2)

@triton.jit
def _scale_min(first, second, high, group):
    shift = (group % 4) * 8
    scales = first >> shift
    minima = second >> shift
    upper = high >> shift
    scale = tl.where(group < 4, scales & 63, (upper & 15) | ((scales >> 2) & 48))
    minimum = tl.where(group < 4, minima & 63, ((upper >> 4) & 15) | ((minima >> 2) & 48))
    return scale.to(tl.float32), minimum.to(tl.float32)

@triton.jit
def _q5_lane(bank, offset, lane, block, codes, scales, ALIGNED: tl.constexpr, CACHE: tl.constexpr):
    dm, s0 = _pair(bank, offset, ALIGNED, CACHE)
    s1, s2 = _pair(bank, offset + 8, ALIGNED, CACHE)
    hi0, hi1 = _pair(bank, offset + 16 + (lane % 4) * 8, ALIGNED, CACHE)
    lo0, lo1 = _pair(bank, offset + 48 + lane * 8, ALIGNED, CACHE)
    return _q5_accumulate((dm, s0, s1, s2, hi0, hi1, lo0, lo1), lane, block, codes, scales)

@triton.jit
def _q5_accumulate(weights, lane, block, codes, scales):
    dm, s0, s1, s2, hi0, hi1, lo0, lo1 = weights
    even = (lane // 4) * 2
    odd = even + 1
    we0 = (lo0 & 0x0f0f0f0f) | (((hi0 >> even) << 4) & 0x10101010)
    we1 = (lo1 & 0x0f0f0f0f) | (((hi1 >> even) << 4) & 0x10101010)
    wo0 = ((lo0 >> 4) & 0x0f0f0f0f) | (((hi0 >> odd) << 4) & 0x10101010)
    wo1 = ((lo1 >> 4) & 0x0f0f0f0f) | (((hi1 >> odd) << 4) & 0x10101010)
    xe0, xe1 = _activation_pair(codes, block * 8 + even, lane % 4)
    xo0, xo1 = _activation_pair(codes, block * 8 + odd, lane % 4)
    dot_e = _dp4a(we1, xe1, _dp4a(we0, xe0, 0))
    dot_o = _dp4a(wo1, xo1, _dp4a(wo0, xo0, 0))
    dot_e += _xor(dot_e, 2)
    dot_o += _xor(dot_o, 2)
    dot_e += _xor(dot_e, 1)
    dot_o += _xor(dot_o, 1)
    ds_e, ds_o = _load_shared_pair(scales + block * 8 + even)
    sc_e, mn_e = _scale_min(s0, s1, s2, even)
    sc_o, mn_o = _scale_min(s0, s1, s2, odd)
    d, dmin = _half(dm), _half(dm >> 16)
    score_e = (d * sc_e) * (dot_e.to(tl.float32) * _half(ds_e)) - (dmin * mn_e) * _half(ds_e >> 16)
    score_o = (d * sc_o) * (dot_o.to(tl.float32) * _half(ds_o)) - (dmin * mn_o) * _half(ds_o >> 16)
    return (score_e + _xor(score_e, 4)) + (score_o + _xor(score_o, 4))
