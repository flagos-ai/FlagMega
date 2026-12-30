# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 IQ4_XS row tasks with one cooperative Q8_1 preparation per CTA."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra import libdevice

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate as _iq4_accumulate,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_broadcast as _iq4_broadcast,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_dot_half as _iq4_dot_half,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_load_pair as _iq4_load_pair,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_packets as _iq4_packets,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_quantize as _iq4_quantize,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_quantize_word as _iq4_quantize_word,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_step as _iq4_step,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_xor as _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_activation_half as _iq4_activation_half,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_coalesced_rows as _iq4_coalesced_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_dot_group as _iq4_dot_group,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_pair as _iq4_fetch_pair,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fetch_row as _iq4_fetch_row,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_fold_k128 as _iq4_fold_k128,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_global_cs64 as _iq4_global_cs64,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_k256_rows as _iq4_k256_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_pipelined_rows as _iq4_pipelined_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_shared64 as _iq4_shared64,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_stage_row as _iq4_stage_row,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_warp_barrier as _iq4_warp_barrier,
)


@triton.jit
def _iq4_fp32_load4(address, WIDE_SOURCE: tl.constexpr, SHARED: tl.constexpr):
    if SHARED or WIDE_SOURCE:
        space: tl.constexpr = "shared" if SHARED else "global.nc"
        return tl.inline_asm_elementwise(
            "ld." + space + ".v4.f32 {$0, $1, $2, $3}, [$4];", "=f,=f,=f,=f,l",
            [address], dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=True, pack=1,
        )
    return tl.load(address), tl.load(address + 1), tl.load(address + 2), tl.load(address + 3)

@triton.jit
def _iq4_fp32_max4(values):
    return tl.maximum(tl.maximum(tl.abs(values[0]), tl.abs(values[1])),
                      tl.maximum(tl.abs(values[2]), tl.abs(values[3])))

@triton.jit
def _iq4_fp32_params(maximum):
    inverse = tl.div_rn(127.0, tl.where(maximum > 0.0, maximum, 1.0))
    scale = tl.where(maximum > 0.0, tl.div_rn(1.0, inverse), 0.0)
    return inverse, scale

@triton.jit
def _iq4_fp32_dequantize(values, inverse, scale):
    return (libdevice.round(values[0] * inverse) * scale,
            libdevice.round(values[1] * inverse) * scale,
            libdevice.round(values[2] * inverse) * scale,
            libdevice.round(values[3] * inverse) * scale)

@triton.jit
def _iq4_fp32_quantize4_contig(source, group_base, lane, WIDE_SOURCE: tl.constexpr,
                               SHARE_HALVES: tl.constexpr = False):
    # K256 projects two rows from the same activation stripe. The half-warps
    # load disjoint groups and exchange the dequantized registers.
    count: tl.constexpr = 2 if SHARE_HALVES else 4
    offset = (lane >> 4) * 2 if SHARE_HALVES else 0
    column = lane & 7
    values = ()
    packed_max = tl.full((), 0.0, tl.float32)
    for group in tl.static_range(count):
        x = _iq4_fp32_load4(source + (group_base + offset + group) * 32 + column * 4,
                            WIDE_SOURCE, False)
        maximum = _iq4_fp32_max4(x)
        for step in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 1 << step))
        values += (x,)
        packed_max = tl.where((lane & (count - 1)) == group, maximum, packed_max)
    inverse, scale = _iq4_fp32_params(packed_max)
    dequantized = ()
    for group in tl.static_range(count):
        leader = (lane & 24) + group
        dequantized += (_iq4_fp32_dequantize(values[group], _iq4_broadcast(inverse, leader),
                                             _iq4_broadcast(scale, leader)),)
    if SHARE_HALVES:
        result = ()
        for group in tl.static_range(4):
            owner = (lane & 15) + (group // 2) * 16
            x = dequantized[group % 2]
            result += ((_iq4_broadcast(x[0], owner), _iq4_broadcast(x[1], owner),
                        _iq4_broadcast(x[2], owner), _iq4_broadcast(x[3], owner)),)
    else:
        result = dequantized
    return result

@triton.jit
def _iq4_fp32_exchange_columns(lo, hi, lane, BIT: tl.constexpr):
    upper = (lane & BIT) != 0
    other = _iq4_xor(tl.where(upper, lo, hi), BIT)
    return tl.where(upper, other, lo), tl.where(upper, hi, other)

@triton.jit
def _iq4_fp32_simt_columns(x, lane):
    # Move contiguous columns into the reference's K8 columns in registers.
    # The two exchanges leave logical column bits [lane0, lane2, lane1].
    x0, x2 = _iq4_fp32_exchange_columns(x[0], x[2], lane, 4)
    x1, x3 = _iq4_fp32_exchange_columns(x[1], x[3], lane, 4)
    x0, x1 = _iq4_fp32_exchange_columns(x0, x1, lane, 2)
    x2, x3 = _iq4_fp32_exchange_columns(x2, x3, lane, 2)
    return x0, x1, x2, x3

@triton.jit
def _iq4_fp32_group_contig(weights, lane, local_group, group_lane, x, acc,
                           FIRST: tl.constexpr):
    column = ((lane & 1) << 2) | ((lane & 6) >> 1)
    return _iq4_fp32_group(weights, lane, local_group, group_lane, x, acc, FIRST, column)

@triton.jit
def _iq4_fp32_weight_scale(header, scales, group):
    delta = header.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    code = ((scales >> (group * 4)) & 15) | (((header >> (16 + group * 2)) & 3) << 4)
    return delta * ((code | 0x4b400000).to(tl.float32, bitcast=True) - 12582944.0)

@triton.jit
def _iq4_fp32_lookup(word):
    return _iq4_packets(word, 0x3f2d1801, 0x766a5d4f, 0xa6998d81, 0xf1d9c5b5)

@triton.jit
def _iq4_fp32_fma4(lo, hi, x, scale, acc, FIRST: tl.constexpr):
    # Decode the biased signed bytes as FP32 and scale the weights before
    # accumulating, just as in the SIMT Q8_1_FP32 path.
    w0, w1, w2, w3 = tl.inline_asm_elementwise(
        """{
        .reg .b32 b<4>;
        prmt.b32 b0, $4, 0x4b400000, 0x7650;
        prmt.b32 b1, $4, 0x4b400000, 0x7651;
        prmt.b32 b2, $5, 0x4b400000, 0x7650;
        prmt.b32 b3, $5, 0x4b400000, 0x7651;
        sub.f32 $0, b0, 0f4b400080;
        sub.f32 $1, b1, 0f4b400080;
        sub.f32 $2, b2, 0f4b400080;
        sub.f32 $3, b3, 0f4b400080;
        }""",
        "=f,=f,=f,=f,r,r", [lo, hi], dtype=(tl.float32, tl.float32, tl.float32, tl.float32),
        is_pure=True, pack=1,
    )
    if FIRST:
        acc = tl.fma(w0 * scale, x[0], (w1 * scale) * x[1])
    else:
        acc = tl.fma(w0 * scale, x[0], acc)
        acc = tl.fma(w1 * scale, x[1], acc)
    acc = tl.fma(w2 * scale, x[2], acc)
    return tl.fma(w3 * scale, x[3], acc)

@triton.jit
def _iq4_fp32_group(weights, lane, local_group, group_lane, x, acc, FIRST: tl.constexpr, column):
    header, scales, w0, w1 = weights
    even = (lane & 1) == 0
    other = _iq4_xor(tl.where(even, w1, w0), 1)
    low = _iq4_broadcast(tl.where(even, w0, other), group_lane + (column >> 2))
    high = _iq4_broadcast(tl.where(even, other, w1), group_lane + (column >> 2))
    indices = tl.inline_asm_elementwise(
        "prmt.b32 $0, $1, $2, $3;", "=r,r,r,r", [low, high, 0x40 + (column & 3) * 0x11],
        dtype=tl.uint32, is_pure=True, pack=1,
    )
    lo, hi = _iq4_fp32_lookup(indices)
    return _iq4_fp32_fma4(lo, hi, x, _iq4_fp32_weight_scale(header, scales, local_group),
                          acc, FIRST)

@triton.jit
def _iq4_fp32_contiguous_dot(weights, lane, group, group_lane, x, acc, FIRST: tl.constexpr):
    header, scales, w0, w1 = weights
    # Each weight lane loads eight packed bytes, shared by the two
    # contiguous four-element packets and both low/high nibble halves.
    word = _iq4_broadcast(w0, group_lane + ((lane >> 1) & 1))
    # Select the word after the shuffle so odd and even activation
    # lanes can share the same eight-byte weight load.
    other = _iq4_broadcast(w1, group_lane + ((lane >> 1) & 1))
    word = tl.where((lane & 1) == 0, word, other)
    lo, hi = _iq4_fp32_lookup(word)
    packet = tl.where((lane & 4) == 0, lo, hi)
    return _iq4_fp32_fma4(packet, packet >> 16, x, _iq4_fp32_weight_scale(header, scales, group),
                          acc, FIRST)

@triton.jit
def _iq4_fp32_fold(acc, CONTIG: tl.constexpr = False):
    acc += _iq4_xor(acc, 2 if CONTIG else 1)
    acc += _iq4_xor(acc, 1 if CONTIG else 4)
    return acc + _iq4_xor(acc, 4 if CONTIG else 2)

@triton.jit
def _iq4_k256_fp32_rows(source, weight, destination, warp, lane, ROWS: tl.constexpr,
                        ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, inject_result, output_row,
                        UP_RANK: tl.constexpr, DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                        INJECT_OUT_SCALE: tl.constexpr):
    tl.static_assert(ROWS >= 2 and ROWS % 2 == 0)
    stripe = (lane >> 3) & 1
    x = _iq4_fp32_quantize4_contig(source, stripe * 4, lane, WIDE_SOURCE, True)
    columns = ()
    for group in tl.static_range(4):
        columns += (_iq4_fp32_simt_columns(x[group], lane),)
    row = warp * ROWS + (lane >> 4) * (ROWS > 1)
    pending = _iq4_fetch_pair(weight, row, lane, 0, 1, ALIGNMENT)
    for row_pair in tl.static_range(triton.cdiv(ROWS, 2)):
        weights = pending
        if row_pair + 1 < triton.cdiv(ROWS, 2):
            pending = _iq4_fetch_pair(weight, row + 2 * (row_pair + 1), lane, 0, 1, ALIGNMENT)
        acc = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            acc = _iq4_fp32_group_contig(weights, lane, stripe * 4 + group, (lane & 24) + 2 * group,
                                        columns[group], acc, group == 0)
        subtotal = _iq4_fp32_fold(acc, True)
        writer = ((lane & 15) == 0) & ((ROWS > 1) | (lane < 16))
        _hc_down_gate_store(destination, inject_result, output_row + row + 2 * row_pair,
                            subtotal + _iq4_xor(subtotal, 8), writer, UP_RANK, DOWN_SCALE,
                            INJECT_IN_SCALE, INJECT_OUT_SCALE)

@triton.jit
def _iq4_stage_fp32(source, shared, warp, lane, K: tl.constexpr, WARPS: tl.constexpr,
                   WIDE_SOURCE: tl.constexpr):
    sublane = lane & 7
    for stripe in tl.range(0, K // 128, WARPS, loop_unroll_factor=1):
        active = stripe + warp < K // 128
        group = tl.where(active, stripe + warp, 0) * 4 + (lane >> 3)
        values = _iq4_fp32_load4(source + group * 32 + sublane * 4, WIDE_SOURCE, False)
        maximum = _iq4_fp32_max4(values)
        for step in tl.static_range(3):
            maximum = tl.maximum(maximum, _iq4_xor(maximum, 1 << step))
        inverse, scale = _iq4_fp32_params(maximum)
        x = _iq4_fp32_dequantize(values, inverse, scale)
        # Transpose to K8 columns and swizzle across banks by group.
        for i in tl.static_range(4):
            column = ((sublane & 1) * 4 + i) ^ (group & 7)
            tl.store(shared + group * 32 + column * 4 + (sublane >> 1), x[i], active)

@triton.jit
def _hc_down_gate_store(destination, inject_result, row, value, writer, UP_RANK: tl.constexpr,
                        DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                        INJECT_OUT_SCALE: tl.constexpr):
    if UP_RANK:
        head = value * DOWN_SCALE
        tl.store(destination + row, head * tl.sigmoid(head), writer & (row < UP_RANK))
        if inject_result is not None:
            gate = tl.sigmoid(value * INJECT_IN_SCALE) * INJECT_OUT_SCALE
            tl.store(inject_result + (row - UP_RANK), gate, writer & (row >= UP_RANK))
    else:
        tl.store(destination + row, value, writer)

@triton.jit
def _iq4_fused_down_fp32_rows(source, weight, destination, inject_result, output_row, warp, lane,
                             K: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                             ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, UP_RANK: tl.constexpr,
                             DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                             INJECT_OUT_SCALE: tl.constexpr):
    pairs: tl.constexpr = K // (512 * SPLIT_K)
    row = warp // SPLIT_K
    split = warp % SPLIT_K
    first = split * pairs
    pending = _iq4_fetch_pair(weight, row, lane, first, K // 256, ALIGNMENT)
    half = (lane >> 3) & 1
    acc = (warp + lane).to(tl.float32) * 0.
    for pair in tl.range(pairs, loop_unroll_factor=1):
        weights = pending
        pair_id = first + pair
        pending = _iq4_fetch_pair(weight, row, lane, pair_id + 1, K // 256, ALIGNMENT,
                                  active=pair + 1 < pairs)
        x = _iq4_fp32_quantize4_contig(source, pair_id * 16 + (lane >> 3) * 4, lane, WIDE_SOURCE)
        subtotal = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            subtotal = _iq4_fp32_contiguous_dot(weights, lane, half * 4 + group, (lane & 24) + 2 * group,
                                                x[group], subtotal, group == 0)
        k128 = _iq4_fp32_fold(subtotal, True)
        for first_lane in tl.static_range(0, 32, 8):
            acc += _iq4_broadcast(k128, first_lane)

    if SPLIT_K > 1:
        allocation = tle.gpu.alloc((WARPS,), tl.float32, nv_mma_shared_layout=False)
        partials = tle.gpu.local_ptr(allocation, (0,))
        tl.store(partials + row * SPLIT_K + split + lane * 0, acc, lane == 0)
        tl.debug_barrier()
        acc = tl.load(partials + row * SPLIT_K + lane, (split == 0) & (lane < SPLIT_K), 0.)
        for delta in tl.static_range(1, SPLIT_K):
            if delta & (delta - 1) == 0:
                acc += _iq4_xor(acc, delta)
    _hc_down_gate_store(destination, inject_result, output_row + row + lane * 0, acc, (split == 0) & (lane == 0),
                        UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)

@triton.jit
def _iq4_direct_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                         WARPS: tl.constexpr, SPLIT_K: tl.constexpr, ALIGNMENT: tl.constexpr,
                         WIDE_SOURCE: tl.constexpr):
    tile: tl.constexpr = WARPS // SPLIT_K
    # The first split keeps its running sum in registers. Store each later
    # K128 subtotal so the writer can add them in the reference's K order.
    # Cap the number of splits when the ordered tail would exceed 512 bytes.
    active_splits: tl.constexpr = (2 if SPLIT_K > 2 and
                                   tile * (K // 128) * (SPLIT_K - 1) // SPLIT_K > 128 else SPLIT_K)
    pairs: tl.constexpr = K // (512 * active_splits)
    tail: tl.constexpr = 4 * pairs * (active_splits - 1)
    warp_split = warp % SPLIT_K
    split = warp_split % active_splits
    first_pair = split * pairs
    row = warp // SPLIT_K
    pending = _iq4_fetch_pair(weight, row, lane, first_pair, K // 256, ALIGNMENT)
    half = (lane >> 3) & 1
    acc = (warp + lane).to(tl.float32) * 0.0
    if active_splits > 1:
        partials = tle.gpu.alloc((triton.next_power_of_2(tile * tail),), tl.float32,
                                  nv_mma_shared_layout=False)
        shared = tle.gpu.local_ptr(partials, (0,))
    for pair in tl.range(pairs):
        weights = pending
        pair_id = first_pair + pair
        pending = _iq4_fetch_pair(weight, row, lane, pair_id + 1, K // 256, ALIGNMENT,
                                  active=pair + 1 < pairs)
        x = _iq4_fp32_quantize4_contig(source, pair_id * 16 + (lane >> 3) * 4, lane, WIDE_SOURCE)
        subtotal = tl.full((), 0.0, tl.float32)
        for group in tl.static_range(4):
            columns = _iq4_fp32_simt_columns(x[group], lane)
            subtotal = _iq4_fp32_group_contig(weights, lane, half * 4 + group, (lane & 24) + 2 * group,
                                             columns, subtotal, group == 0)
        k128 = _iq4_fp32_fold(subtotal, True)
        if active_splits > 1:
            slot = row * tail + (pair_id - pairs) * 4 + (lane >> 3)
            writer = (warp_split < active_splits) & (split != 0) & ((lane & 7) == 0)
            # Every loop iteration writes disjoint slots. Keep the compiler
            # from inserting a barrier on the loop back edge.
            tl.inline_asm_elementwise(
                "{ .reg .pred p; setp.ne.u32 p, $3, 0; "
                "@p st.shared.b32 [$1], $2; mov.u32 $0, 0; }",
                "=r,l,r,r", [shared + slot, k128.to(tl.uint32, bitcast=True), writer.to(tl.int32)],
                dtype=tl.int32, is_pure=False, pack=1,
            )
        for first_lane in tl.static_range(0, 32, 8):
            acc += _iq4_broadcast(k128, first_lane)

    if active_splits > 1:
        tl.debug_barrier()
        for stripe in tl.range(0, tail, 4, loop_unroll_factor=2):
            ptr = shared + row * tail + stripe + lane * 0
            k0, k1, k2, k3 = _iq4_fp32_load4(ptr, True, True)
            acc += k0
            acc += k1
            acc += k2
            acc += k3
    tl.store(destination + row + lane * 0, acc, (warp_split == 0) & (lane == 0))

@triton.jit
def _iq4_pipelined_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                             ROWS: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                             ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
                             inject_result, output_row, UP_RANK: tl.constexpr, DOWN_SCALE: tl.constexpr,
                             INJECT_IN_SCALE: tl.constexpr, INJECT_OUT_SCALE: tl.constexpr):
    tl.static_assert(K >= 512 and K <= 8192 and K % (512 * SPLIT_K) == 0)
    if ROWS == 1 and UP_RANK:
        _iq4_fused_down_fp32_rows(source, weight, destination, inject_result, output_row, warp, lane,
                                  K, WARPS, SPLIT_K, ALIGNMENT, WIDE_SOURCE, UP_RANK, DOWN_SCALE,
                                  INJECT_IN_SCALE, INJECT_OUT_SCALE)
    elif ROWS == 1:
        _iq4_direct_fp32_rows(source, weight, destination, warp, lane, K, WARPS, SPLIT_K,
                              ALIGNMENT, WIDE_SOURCE)
    else:
        _iq4_shared_fp32_rows(source, weight, destination, warp, lane, K, ROWS, WARPS,
                              ALIGNMENT, WIDE_SOURCE, inject_result, output_row, UP_RANK,
                              DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)

@triton.jit
def _iq4_shared_fp32_rows(source, weight, destination, warp, lane, K: tl.constexpr,
                         ROWS: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr,
                         WIDE_SOURCE: tl.constexpr, inject_result, output_row, UP_RANK: tl.constexpr,
                         DOWN_SCALE: tl.constexpr, INJECT_IN_SCALE: tl.constexpr,
                         INJECT_OUT_SCALE: tl.constexpr):
    pairs: tl.constexpr = K // 512
    row_base = warp * ROWS
    pending = _iq4_fetch_pair(weight, row_base, lane, 0, K // 256, ALIGNMENT)
    storage = tle.gpu.alloc((triton.next_power_of_2(K),), tl.float32, nv_mma_shared_layout=False)
    shared = tle.gpu.local_ptr(storage, (0,))
    _iq4_stage_fp32(source, shared, warp, lane, K, WARPS, WIDE_SOURCE)
    tl.debug_barrier()
    column = lane & 7
    half = (lane >> 3) & 1
    for row in tl.static_range(ROWS):
        row_id = row_base + row
        acc = (warp + lane).to(tl.float32) * 0.0
        for pair in tl.static_range(pairs):
            weights = pending
            if pair + 1 < pairs:
                pending = _iq4_fetch_pair(weight, row_id, lane, pair + 1, K // 256, ALIGNMENT)
            elif row + 1 < ROWS:
                pending = _iq4_fetch_pair(weight, row_id + 1, lane, 0, K // 256, ALIGNMENT)
            group_base = pair * 16 + (lane >> 3) * 4
            subtotal = tl.full((), 0.0, tl.float32)
            for g in tl.static_range(4):
                group = group_base + g
                x = _iq4_fp32_load4(shared + group * 32 + (column ^ (group & 7)) * 4, True, True)
                subtotal = _iq4_fp32_group(weights, lane, half * 4 + g, (lane & 24) + 2 * g,
                                          x, subtotal, g == 0, column)
            k128 = _iq4_fp32_fold(subtotal)
            for first_lane in tl.static_range(0, 32, 8):
                acc += _iq4_broadcast(k128, first_lane)
        _hc_down_gate_store(destination, inject_result, output_row + row_id + lane * 0, acc, lane == 0,
                            UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)

@triton.jit
def _flagmega_iq4_k256_collapse_fp32(
    source, weight, norm, destination, start, WIDTH: tl.constexpr, HC_COUNT: tl.constexpr,
    TILE_C: tl.constexpr, WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    STREAM_SCALE: tl.constexpr,
):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    stripe = (lane >> 3) & 1
    x = _iq4_fp32_quantize4_contig(source, stripe * 4, lane, WIDE_SOURCE, True)
    columns = ()
    for group in tl.static_range(4):
        columns += (_iq4_fp32_simt_columns(x[group], lane),)
    # Each half warp computes a column. Both K128 halves fit in its
    # registers, and those activations are reused for every stream.
    for tile in tl.static_range(triton.cdiv(TILE_C, WARPS * 2)):
        local_col = tile * WARPS * 2 + warp * 2 + (lane >> 4)
        col = start + tl.where(local_col < TILE_C, local_col, 0)
        accum = tl.full((), 0., tl.float32)
        writer = ((lane & 15) == 0) & (local_col < TILE_C)
        for stream in tl.static_range(HC_COUNT):
            row = stream * WIDTH + col
            weights = _iq4_fetch_pair(weight, row, lane, 0, 1, ALIGNMENT)
            value = tl.full((), 0., tl.float32)
            for group in tl.static_range(4):
                value = _iq4_fp32_group_contig(weights, lane, stripe * 4 + group,
                                               (lane & 24) + 2 * group, columns[group], value, group == 0)
            subtotal = _iq4_fp32_fold(value, True)
            logit = subtotal + _iq4_xor(subtotal, 8)
            stream_value = tl.load(norm + row, writer, 0.)
            accum += stream_value * tl.sigmoid(logit)
        tl.store(destination + col, accum * STREAM_SCALE, writer)
