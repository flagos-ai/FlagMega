# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Activation packets and tiled expert gate/up operations."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import iq4_xs_packets


@triton.jit
def _shuffle_xor(value, distance: tl.constexpr):
    return tl.inline_asm_elementwise(
        "shfl.sync.bfly.b32 $0, $1, $2, 31, -1;",
        "=r,r,n", [value.to(tl.uint32, bitcast=True), distance],
        dtype=tl.uint32, is_pure=True, pack=1,
    ).to(value.dtype, bitcast=True)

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
def _quantize_q8_1(x, maximum):
    # Seed the reciprocal with amax / 127, then refine against amax itself.
    # Rescale very small groups to keep the reciprocal seed in the normal range.
    small = maximum < 7.888609052210118e-31
    factor = tl.where(small, 4294967296.0, 1.0)
    code, scale = tl.inline_asm_elementwise(
        """{
        .reg .f32 d, inv, neg_maximum, neg_inv, error, y, bias;
        .reg .b32 bits;
        .reg .pred zero;
        mul.rn.f32 d, $3, 0f3c010204;
        setp.eq.f32 zero, $3, 0f00000000;
        rcp.approx.ftz.f32 inv, d;
        neg.f32 neg_maximum, $3;
        fma.rn.f32 error, neg_maximum, inv, 0f42fe0000;
        mul.rn.f32 error, error, 0f3c010204;
        fma.rn.f32 inv, inv, error, inv;
        neg.f32 neg_inv, inv;
        fma.rn.f32 error, neg_inv, d, 0f3f800000;
        fma.rn.f32 d, d, error, d;
        mul.rn.f32 y, $2, inv;
        mov.b32 bits, y;
        lop3.b32 bits, bits, 0x80000000, 0x3f000000, 0xea;
        mov.b32 bias, bits;
        add.rz.f32 y, y, bias;
        cvt.rzi.s32.f32 $0, y;
        @zero mov.b32 $0, 0;
        @zero mov.f32 d, 0f00000000;
        mov.f32 $1, d;
        }""",
        "=r,=f,f,f", [x * factor, maximum * factor],
        dtype=(tl.int32, tl.float32), is_pure=True, pack=1,
    )
    return code, scale * tl.where(small, 2.3283064365386963e-10, 1.0)

@triton.jit
def _store_q8(codes, scales, group, lane, code, scale):
    lower = _pack_q8(code)
    upper = _shuffle_xor(lower, 4)
    # Inline predicated stores avoid a barrier inside the prologue loop.
    tl.inline_asm_elementwise(
        """{ .reg .pred write;
        setp.eq.u32 write, $4, 0;
        @write st.shared.v2.u32 [$1], {$2, $3};
        mov.u32 $0, 0; }""",
        "=r,l,r,r,r", [codes + group * 4 + (lane >> 3), lower, upper, lane & 7],
        dtype=tl.int32, is_pure=False, pack=1,
    )
    tl.inline_asm_elementwise(
        """{ .reg .pred write;
        setp.eq.u32 write, $3, 0;
        @write st.shared.b32 [$1], $2;
        mov.u32 $0, 0; }""",
        "=r,l,r,r", [scales + group, scale.to(tl.uint32, bitcast=True), lane],
        dtype=tl.int32, is_pure=False, pack=1,
    )

@triton.jit
def _load_u64(bank, offset, ALIGNED: tl.constexpr):
    if ALIGNED:
        bits = tl.load(bank.to(tl.pointer_type(tl.uint64)) + offset)
        return bits.to(tl.uint32), (bits >> 32).to(tl.uint32)
    base = bank + offset * 8
    lo = tl.load(base).to(tl.uint32)
    hi = tl.load(base + 4).to(tl.uint32)
    for byte in tl.static_range(1, 4):
        lo |= tl.load(base + byte).to(tl.uint32) << (8 * byte)
        hi |= tl.load(base + byte + 4).to(tl.uint32) << (8 * byte)
    return lo, hi

@triton.jit
def _load_weights(bank, block, half_lane, ALIGNED: tl.constexpr):
    header, scales = _load_u64(bank, block, ALIGNED)
    low, high = _load_u64(bank, block + 1 + half_lane, ALIGNED)
    return header, scales, low, high

@triton.jit
def _accumulate(weights, group, x_low, x_high, x_scale, acc):
    header, scales, w0, w1 = weights
    code = ((scales >> (4 * group)) & 15) | (((header >> (16 + 2 * group)) & 3) << 4)
    weight_scale = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    lo0, hi0 = iq4_xs_packets(w0)
    lo1, hi1 = iq4_xs_packets(w1)
    dot = tl.inline_asm_elementwise(
        """{
        .reg .s32 partial;
        dp4a.s32.s32 partial, $1, $5, 0;
        dp4a.s32.s32 partial, $2, $6, partial;
        dp4a.s32.s32 partial, $3, $7, partial;
        dp4a.s32.s32 $0, $4, $8, partial;
        }""",
        "=r,r,r,r,r,r,r,r,r",
        [lo0, hi0, lo1, hi1, x_low.to(tl.uint32), x_high.to(tl.uint32),
         (x_low >> 32).to(tl.uint32), (x_high >> 32).to(tl.uint32)],
        dtype=tl.int32, is_pure=True, pack=1,
    )
    scaled = (dot * (code.to(tl.int32) - 32)).to(tl.float32) * x_scale
    return tl.fma(scaled, weight_scale, acc)

@triton.jit
def _pair_block(pair, half, BLOCKS: tl.constexpr):
    return tl.minimum(2 * pair + half, BLOCKS - 1)

@triton.jit
def _load_activation(codes, scales, block, group, chunk):
    x_group = block * 8 + group
    x_word = codes + x_group * 4 + chunk
    return tl.load(x_word), tl.load(x_word + 2), tl.load(scales + x_group)

@triton.jit
def routed_gate_up_v2(value, ids, gate, up, result, K: tl.constexpr, N: tl.constexpr,
                      TILE: tl.constexpr, WARPS: tl.constexpr, PAIR_UNROLL: tl.constexpr,
                      GATE_ALIGNED: tl.constexpr = True, UP_ALIGNED: tl.constexpr = True,
                      PREFETCH: tl.constexpr = False):
    """Each warp owns one or more rows and computes two K256 blocks at a time."""
    BLOCKS: tl.constexpr = K // 256
    PAIRS: tl.constexpr = triton.cdiv(BLOCKS, 2)
    ROWS: tl.constexpr = TILE // WARPS
    GROUPS: tl.constexpr = K // 32
    task = tl.program_id(0)
    route = task // (N // TILE)
    row_base = task % (N // TILE) * TILE
    expert = tl.load(ids + route).to(tl.int64)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = gpu.set_layout(tl.arange(0, WARPS), gpu.SlicedEncoding(1, layout))
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, layout))[None, :]
    code_mem = gpu.alloc((K // 8,), tl.uint64, nv_mma_shared_layout=False, alignment_bytes=16)
    scale_mem = gpu.alloc((GROUPS,), tl.float32, nv_mma_shared_layout=False, alignment_bytes=16)
    codes = gpu.local_ptr(code_mem, (0,))
    scales = gpu.local_ptr(scale_mem, (0,))

    for iteration in tl.range(GROUPS // WARPS, loop_unroll_factor=1):
        group = iteration * WARPS + warp[:, None]
        x = tl.load(value + group * 32 + lane)
        maximum = tl.max(tl.abs(x), 1)[:, None]
        code, scale = _quantize_q8_1(x, maximum)
        _store_q8(codes, scales, group, lane, code, scale)
    tl.debug_barrier()

    half_lane = lane & 15
    half = lane >> 4
    group = half_lane >> 1
    chunk = half_lane & 1
    row_start = row_base + warp
    base = (expert * N + row_start[:, None]) * (BLOCKS * 17)
    gate_acc, up_acc = (), ()
    for _row in tl.static_range(ROWS):
        zero = gpu.set_layout(tl.full((WARPS, 32), 0., tl.float32), layout)
        gate_acc += (zero,)
        up_acc += (zero,)

    # Each unroll group can either stream pairs or issue all the weight loads
    # before consuming them. Both schedules share activation packets across rows.
    BATCH: tl.constexpr = min(PAIR_UNROLL, PAIRS) if PREFETCH else 1
    for start in tl.range(0, PAIRS, BATCH, loop_unroll_factor=1 if PREFETCH else PAIR_UNROLL):
        gate_batch, up_batch = (), ()
        for index in tl.static_range(BATCH):
            pair = tl.minimum(start + index, PAIRS - 1)
            block = _pair_block(pair, half, BLOCKS)
            for row in tl.static_range(ROWS):
                offset = base + row * WARPS * BLOCKS * 17 + block * 17
                gate_batch += (_load_weights(gate, offset, half_lane, GATE_ALIGNED),)
                up_batch += (_load_weights(up, offset, half_lane, UP_ALIGNED),)
        for index in tl.static_range(BATCH):
            pair = tl.minimum(start + index, PAIRS - 1)
            block = _pair_block(pair, half, BLOCKS)
            x_low, x_high, x_scale = _load_activation(codes, scales, block, group, chunk)
            if BLOCKS % 2:
                x_scale = tl.where(2 * pair + half < BLOCKS, x_scale, 0.)
            if PAIRS % BATCH:
                x_scale = tl.where(start + index < PAIRS, x_scale, 0.)
            next_gate, next_up = (), ()
            for row in tl.static_range(ROWS):
                next_gate += (_accumulate(gate_batch[index * ROWS + row],
                                          group, x_low, x_high, x_scale, gate_acc[row]),)
                next_up += (_accumulate(up_batch[index * ROWS + row],
                                        group, x_low, x_high, x_scale, up_acc[row]),)
            gate_acc, up_acc = next_gate, next_up

    for row in tl.static_range(ROWS):
        vg, vu = tl.sum(gate_acc[row], 1), tl.sum(up_acc[row], 1)
        tl.store(result + route * N + row_start + row * WARPS, (vg * tl.sigmoid(vg)) * vu)
