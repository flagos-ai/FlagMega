# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stage IQ4_XS weights and activation packets for tiled row projections."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_load_pair,
    _iq4_xor,
)


@triton.jit
def _iq4_activation_half(packed, group, half):
    return tl.inline_asm_elementwise(
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l",
        [packed + group * 8 + half * 4],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1,
    )

@triton.jit
def _iq4_global_cs64(address, active):
    return tl.inline_asm_elementwise(
        """{ .reg .pred p; setp.ne.u32 p, $3, 0;
        @p ld.global.cs.v2.u32 {$0, $1}, [$2];
        @!p mov.u32 $0, 0; @!p mov.u32 $1, 0; }""",
        "=r,=r,l,r", [address, active.to(tl.uint32)],
        dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )

@triton.jit
def _iq4_fetch_row(address, lane, ALIGNMENT: tl.constexpr):
    width: tl.constexpr = max(4, ALIGNMENT)
    packets = ()
    for chunk in tl.static_range(triton.cdiv(1088, 32 * width)):
        offset = (chunk * 32 + lane) * width
        active = offset < 1088
        if ALIGNMENT == 16:
            packet = tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $5, 0;
                @p ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];
                @!p mov.u32 $0, 0; @!p mov.u32 $1, 0;
                @!p mov.u32 $2, 0; @!p mov.u32 $3, 0; }""",
                "=r,=r,=r,=r,l,r", [address + offset, active.to(tl.uint32)],
                dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1,
            )
        elif ALIGNMENT == 8:
            packet = _iq4_global_cs64(address + offset, active)
        else:
            if ALIGNMENT == 4:
                word = tl.load((address + offset).to(tl.pointer_type(tl.uint32)), active, 0)
            else:
                word = tl.full((), 0, tl.uint32)
                for byte in tl.static_range(4):
                    word |= tl.load(address + offset + byte, active, 0).to(tl.uint32) << (8 * byte)
            packet = (word,)
        packets += (packet,)
    return packets

@triton.jit
def _iq4_stage_row(shared, tail, lane, packets, ALIGNMENT: tl.constexpr):
    width: tl.constexpr = max(4, ALIGNMENT)
    for chunk in tl.static_range(triton.cdiv(1088, 32 * width)):
        offset = (chunk * 32 + lane) * width
        address = shared + offset if chunk * 32 * width < 1024 else tail + (offset - 1024)
        active = (offset < 1088).to(tl.uint32)
        words = packets[chunk]
        if ALIGNMENT == 16:
            tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $6, 0;
                @p st.shared.v4.u32 [$1], {$2, $3, $4, $5}; mov.u32 $0, 0; }""",
                "=r,l,r,r,r,r,r", [address, words[0], words[1], words[2], words[3], active],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        elif ALIGNMENT == 8:
            tl.inline_asm_elementwise(
                """{ .reg .pred p; setp.ne.u32 p, $4, 0;
                @p st.shared.v2.u32 [$1], {$2, $3}; mov.u32 $0, 0; }""",
                "=r,l,r,r,r", [address, words[0], words[1], active],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        else:
            tl.store(address.to(tl.pointer_type(tl.uint32, 3)), words[0], active != 0)

@triton.jit
def _iq4_warp_barrier():
    tl.inline_asm_elementwise("bar.warp.sync -1; mov.u32 $0, 0;", "=r", [],
                              dtype=tl.int32, is_pure=False, pack=1)

@triton.jit
def _iq4_shared64(address):
    return tl.inline_asm_elementwise(
        "ld.shared.v2.u32 {$0, $1}, [$2];", "=r,=r,l", [address],
        dtype=(tl.uint32, tl.uint32), is_pure=False, pack=1,
    )

@triton.jit
def _iq4_dot_group(s0, s1, address, packed, scales, block, sub, half: tl.constexpr, tables):
    # Each IQ4 group is 16 bytes but starts at an 8-byte-aligned address.

    a0, a1 = _iq4_shared64(address)
    b0, b1 = _iq4_shared64(address + 8)
    group = block * 8 + sub + half * 4
    x0, x1, x2, x3 = _iq4_activation_half(packed, group, 0)
    y0, y1, y2, y3 = _iq4_activation_half(packed, group, 1)
    lo, weight_scale = _iq4_dot_half(s0, s1, a0, a1, sub + half * 4, x0, x1, x2, x3, tables)
    hi, _ = _iq4_dot_half(s0, s1, b0, b1, sub + half * 4, y0, y1, y2, y3, tables)
    partial = weight_scale * ((lo + hi).to(tl.float32) * tl.load(scales + group))
    k64 = partial + _iq4_xor(partial, 2)
    return k64 + _iq4_xor(k64, 1)

@triton.jit
def _iq4_coalesced_rows(weight, destination, packed, scales, warp, lane, first_row,
                        ROWS: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, tables):
    # FlagTree shared allocations require power-of-two shapes. The last
    # block's high K128 starts at byte 1024, exactly at the segment boundary.

    body = tle.gpu.alloc((WARPS * 256,), tl.uint32, nv_mma_shared_layout=False)
    end = tle.gpu.alloc((WARPS * 16,), tl.uint32, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(body, (0,)).to(tl.pointer_type(tl.uint8, 3)) + warp * 1024
    tail = tle.gpu.local_ptr(end, (0,)).to(tl.pointer_type(tl.uint8, 3)) + warp * 64
    block = lane >> 2
    sub = lane & 3
    header = shared + block * 136
    bytes_lo = header + 8 + sub * 16
    bytes_hi = tl.where(block == 7, tail + sub * 16, bytes_lo + 64)
    pending = first_row
    for row in tl.static_range(ROWS):
        current = pending
        if row + 1 < ROWS:
            pending = _iq4_fetch_row(weight + (warp * ROWS + row + 1) * 1088, lane, ALIGNMENT)
        _iq4_stage_row(shared, tail, lane, current, ALIGNMENT)
        _iq4_warp_barrier()
        s0, s1 = _iq4_shared64(header)
        lo = _iq4_dot_group(s0, s1, bytes_lo, packed, scales, block, sub, 0, tables)
        hi = _iq4_dot_group(s0, s1, bytes_hi, packed, scales, block, sub, 1, tables)
        if row + 1 < ROWS:
            _iq4_warp_barrier()
        accum = 0.0
        for block_lane in tl.static_range(0, 32, 4):
            # Preserve the two consecutive additions of the original K128 fold.
            accum += _iq4_broadcast(lo, block_lane)
            accum += _iq4_broadcast(hi, block_lane)
        tl.store(destination + warp * ROWS + row + lane * 0, accum, lane == 0)

@triton.jit
def _iq4_fetch_pair(weight, row, lane, pair, BLOCKS: tl.constexpr, ALIGNMENT: tl.constexpr,
                    STREAMING: tl.constexpr = True, active=True):

    block = 0 if BLOCKS == 1 else pair * 2 + (lane >> 4)
    offset = row * (BLOCKS * 136) + block * 136
    part = lane & 15
    active = active & (block < BLOCKS) & (lane < 32)
    if ALIGNMENT >= 8 and STREAMING:
        s0, s1 = _iq4_global_cs64(weight + offset, active)
        w0, w1 = _iq4_global_cs64(weight + offset + 8 + part * 8, active)
    else:
        s0, s1 = _iq4_load_pair(weight, offset, active, ALIGNMENT)
        w0, w1 = _iq4_load_pair(weight, offset + 8 + part * 8, active, ALIGNMENT)
    return s0, s1, w0, w1

@triton.jit
def _iq4_fold_k128(dot, scale):

    dot += _iq4_xor(dot, 1)
    partial = scale[0] * (dot.to(tl.float32) * scale[1])
    k128 = partial + _iq4_xor(partial, 4)
    return k128 + _iq4_xor(k128, 2)

@triton.jit
def _iq4_k256_rows(weight, destination, packed, scales, warp, lane, first_pair,
                    ROW_PAIRS: tl.constexpr, ALIGNMENT: tl.constexpr, tables):

    lane_row = lane >> 4
    part = lane & 15
    group = part >> 1
    x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
    act_scale = tl.load(scales + group)
    first_row = warp * (2 * ROW_PAIRS) + lane_row
    pending = first_pair
    for row_pair in tl.static_range(ROW_PAIRS):
        s0, s1, w0, w1 = pending
        row = first_row + 2 * row_pair
        if row_pair + 1 < ROW_PAIRS:
            pending = _iq4_fetch_pair(weight, row + 2, lane, 0, 1, ALIGNMENT)
        dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, group, x0, x1, x2, x3, tables)
        subtotal = _iq4_fold_k128(dot, (weight_scale, act_scale))
        # The XOR stays inside each 16-lane row's two K128 halves.
        result = subtotal + _iq4_xor(subtotal, 8)
        tl.store(destination + row, result, part == 0)

@triton.jit
def _iq4_pipelined_rows(weight, destination, packed, scales, warp, lane, first_weight, row_base, first_pair,
                        K: tl.constexpr, ROWS: tl.constexpr, SPLIT_K: tl.constexpr,
                        ALIGNMENT: tl.constexpr, STREAMING: tl.constexpr, tables):

    part = lane & 15
    pending = first_weight
    blocks: tl.constexpr = K // 256
    local_pairs: tl.constexpr = (K // 512) // SPLIT_K
    for row in tl.static_range(ROWS):
        row_id = row_base + row
        accum = (warp + lane).to(tl.float32) * 0.0
        compensation = accum
        for pair in tl.static_range(local_pairs):
            s0, s1, w0, w1 = pending
            pair_id = first_pair + pair
            if pair + 1 < local_pairs:
                pending = _iq4_fetch_pair(weight, row_id, lane, pair_id + 1, blocks, ALIGNMENT, STREAMING)
            elif row + 1 < ROWS:
                pending = _iq4_fetch_pair(weight, row_id + 1, lane, first_pair, blocks, ALIGNMENT, STREAMING)
            group = (pair_id * 2 + (lane >> 4)) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
            dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
            k128 = _iq4_fold_k128(dot, (weight_scale, tl.load(scales + group)))
            for first_lane in tl.static_range(0, 32, 8):
                accum, compensation = _iq4_accumulate(
                    accum, compensation, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                )
        tl.store(destination + row_id * SPLIT_K + warp % SPLIT_K + lane * 0, accum, lane == 0)
