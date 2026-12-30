# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Packed IQ4_XS activation and weight arithmetic."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.exact_packets import (
    _flagmega_iq4_v2_decode_and_fma_one,
    _flagmega_iq4_v2_fp32_pair,
    _flagmega_iq4_v2_load_activation_stripe,
    _flagmega_iq4_v2_lookup_and_fma_one,
    _flagmega_iq4_v2_q8_parameters_subwarp,
    _flagmega_iq4_v2_shfl_idx_reg,
    _flagmega_iq4_v2_store_x_deq_transposed,
    _flagmega_iq4_v2_write,
    _flagmega_iq4_v2_xor,
)


@triton.jit
def _flagmega_iq4_v2_accumulate_exact_simt_pair(
    weights, lane, x_deq, group0, table, MAGIC: tl.constexpr,
):
    column = lane & 7
    sel_byte = (0x40 + (column & 3) * 0x11).to(tl.uint32)
    src_off = (lane & 24) + (column >> 2)
    header, scales, w0, w1 = weights
    even = (lane & 1) == 0
    recv = _flagmega_iq4_v2_xor(tl.where(even, w1, w0), 1)
    wa = tl.where(even, w0, recv)
    wb = tl.where(even, recv, w1)
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    if MAGIC:
        low = scales >> ((lane & 8) * 2)
        high = header >> (16 + (lane & 8))
    else:
        grp = (lane >> 1) & 7
        code = ((scales >> (4 * grp)) & 15) | (((header >> (16 + 2 * grp)) & 3) << 4)
        ws = delta * (code.to(tl.float32) - 32.)
    acc = tl.full((), 0., tl.float32)
    for g in tl.static_range(4):
        group = group0 + g
        x0, x1, x2, x3 = tl.inline_asm_elementwise(
            "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
            "=f,=f,=f,=f,l", [x_deq + group * 32 + (column ^ (group & 7)) * 4],
            dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
        src = src_off + 2 * g
        pa = _flagmega_iq4_v2_shfl_idx_reg(wa, src)
        pb = _flagmega_iq4_v2_shfl_idx_reg(wb, src)
        if not MAGIC:
            acc = _flagmega_iq4_v2_decode_and_fma_one(
                _flagmega_iq4_v2_shfl_idx_reg(ws, src), pa, pb, sel_byte, x0, x1, x2, x3, acc, g == 0,
            )
        else:
            # Header and scales are already replicated within each half-warp.
            code = ((low >> (4 * g)) & 15) | (((high >> (2 * g)) & 3) << 4)
            biased = (code | 0x4b400000).to(tl.float32, bitcast=True)
            ws = delta * (biased - 12582944.0)
            acc = _flagmega_iq4_v2_lookup_and_fma_one(ws, pa, pb, sel_byte, table, x0, x1, x2, x3, acc, g == 0)
    acc += _flagmega_iq4_v2_xor(acc, 1)
    acc += _flagmega_iq4_v2_xor(acc, 4)
    return acc + _flagmega_iq4_v2_xor(acc, 2)


@triton.jit
def _flagmega_iq4_v2_store_tail(ptr, chunk, mask):
    tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p st.shared.b32 [$1], $2; mov.u32 $0, 0; }""",
        "=r,l,r,r", [ptr, chunk.to(tl.uint32, bitcast=True), mask.to(tl.int32)],
        dtype=tl.int32, is_pure=False, pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_load_tail(ptr, mask):
    return tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $5, 0;
        @p ld.shared.v4.f32 {$0, $1, $2, $3}, [$4]; }""",
        "=f,=f,=f,=f,l,r", [ptr, mask.to(tl.int32)],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
    )


@triton.jit
def _flagmega_iq4_v2_fp32_simt(
    source, weight, destination, gate, output_row, N: tl.constexpr, K: tl.constexpr,
    TILE: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    WITH_GATES: tl.constexpr, CACHE: tl.constexpr, MAGIC: tl.constexpr = False,
):
    TOTAL_STRIPES: tl.constexpr = K // 128
    SPLIT_K: tl.constexpr = max(1, WARPS // TILE)
    rows: tl.constexpr = max(1, TILE // WARPS)
    tl.static_assert(K == 4096 and TOTAL_STRIPES % WARPS == 0)
    tl.static_assert(WARPS * rows == TILE * SPLIT_K and (K // 512) % SPLIT_K == 0)
    pairs: tl.constexpr = (K // 512) // SPLIT_K
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    if MAGIC:
        # Bias the signed IQ4_XS values by 128. Injecting the byte into
        # FP32 at 2^23 and subtracting the bias produces the exact integer.
        table_lo = tl.where((lane & 4) == 0, 0x3f2d1801, 0x766a5d4f)
        table_hi = tl.where((lane & 4) == 0, 0xa6998d81, 0xf1d9c5b5)
        table_word = tl.where((lane & 8) == 0, table_lo, table_hi).to(tl.uint32)
        table_byte = (table_word >> ((lane & 3) * 8)) & 255
        table = (table_byte | 0x4b400000).to(tl.float32, bitcast=True) - 12583040.0
    else:
        table = tl.full((), 0., tl.float32)
    row_in_cta = (warp // SPLIT_K) * rows
    part = warp % SPLIT_K
    first_row = output_row + row_in_cta
    first_pair = part * pairs
    row_base = (first_row * (K // 256) + 2 * first_pair + lane // 16) * 136

    # Issue the first aligned pair loads before preparing the shared activation row.
    preloaded = ()
    for r in tl.static_range(rows):
        offset = row_base + r * (K // 256) * 136
        preloaded += (_flagmega_iq4_v2_fp32_pair(weight, offset, lane, ALIGNMENT, CACHE),)

    x_storage = tle.gpu.alloc((K,), tl.float32, nv_mma_shared_layout=False)
    x_deq = tle.gpu.local_ptr(x_storage, (0,))
    if SPLIT_K > 1:
        TAIL_PAIRS: tl.constexpr = (SPLIT_K - 1) * pairs
        # TLE requires a power-of-two allocation. Pad the final plane for split-K4.
        tail_storage = tle.gpu.alloc((4 * TILE * triton.next_power_of_2(TAIL_PAIRS),), tl.float32,
                                     nv_mma_shared_layout=False)
        tail = tle.gpu.local_ptr(tail_storage, (0,)) + row_in_cta * 4
    # Use distinct leader lanes to quantize several stripes with one division sequence.
    stripe_count: tl.constexpr = TOTAL_STRIPES // WARPS
    stripe_pack: tl.constexpr = min(stripe_count, 4)
    for batch in tl.static_range(stripe_count // stripe_pack):
        stripes = ()
        maximum = tl.full((), 0.0, tl.float32)
        for stripe_index in tl.static_range(stripe_pack):
            stripe = (batch * stripe_pack + stripe_index) * WARPS + warp
            current = _flagmega_iq4_v2_load_activation_stripe(source, stripe, lane, WIDE_SOURCE)
            stripes += (current,)
            maximum = tl.where((lane & (stripe_pack - 1)) == stripe_index, current[6], maximum)

        inverse, scale = _flagmega_iq4_v2_q8_parameters_subwarp(maximum, lane, stripe_pack)
        for stripe_index in tl.static_range(stripe_pack):
            group, sublane, x0, x1, x2, x3, _ = stripes[stripe_index]
            src_lane = (lane & 24) + stripe_index
            _flagmega_iq4_v2_store_x_deq_transposed(
                x_deq, group, sublane, x0, x1, x2, x3,
                _flagmega_iq4_v2_shfl_idx_reg(inverse, src_lane),
                _flagmega_iq4_v2_shfl_idx_reg(scale, src_lane),
            )
    tl.debug_barrier()

    for r in tl.static_range(rows):
        accum = tle.gpu.set_layout(tl.full((WARPS, 32), 0, tl.float32), layout)
        weights = preloaded[r]
        for pair in tl.static_range(pairs):
            if pair + 1 < pairs:
                offset = row_base + (r * (K // 256) + 2 * (pair + 1)) * 136
                next_weights = _flagmega_iq4_v2_fp32_pair(weight, offset, lane, ALIGNMENT, CACHE)
            group0 = (first_pair + pair) * 16 + (lane // 8) * 4
            chunk = _flagmega_iq4_v2_accumulate_exact_simt_pair(weights, lane, x_deq, group0, table, MAGIC)
            if SPLIT_K > 1:
                tail_slot = ((part - 1) * pairs + pair) * (4 * TILE) + (lane >> 3)
                _flagmega_iq4_v2_store_tail(tail + tail_slot, chunk, (part != 0) & ((lane & 7) == 0))
            # Add the four K128 reductions in increasing K order.
            accum += _flagmega_iq4_v2_shfl_idx_reg(chunk, 0)
            accum += _flagmega_iq4_v2_shfl_idx_reg(chunk, 8)
            accum += _flagmega_iq4_v2_shfl_idx_reg(chunk, 16)
            accum += _flagmega_iq4_v2_shfl_idx_reg(chunk, 24)
            if pair + 1 < pairs:
                weights = next_weights
        writer = (part == 0) & (lane == 0)
        if SPLIT_K > 1:
            tl.debug_barrier()
            # Reload individual K128 sums to preserve the reference's sequential FP32 addition.
            for t in tl.static_range(TAIL_PAIRS):
                k0, k1, k2, k3 = _flagmega_iq4_v2_load_tail(tail + t * (4 * TILE), writer)
                accum += k0
                accum += k1
                accum += k2
                accum += k3
        _flagmega_iq4_v2_write(destination + first_row + r, gate, accum, writer, N, WITH_GATES)
