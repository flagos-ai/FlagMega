# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dispatch IQ4_XS rows to the selected activation and reduction schedule."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.fp32 import (
    _iq4_k256_fp32_rows,
    _iq4_pipelined_fp32_rows,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_accumulate,
    _iq4_broadcast,
    _iq4_dot_half,
    _iq4_quantize,
    _iq4_step,
    _iq4_xor,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.staging import (
    _iq4_activation_half,
    _iq4_coalesced_rows,
    _iq4_fetch_pair,
    _iq4_fetch_row,
    _iq4_k256_rows,
    _iq4_pipelined_rows,
)


@triton.jit
def iq4_xs_dp4a_rows(
    source, weight, destination, K: tl.constexpr, TILE: tl.constexpr,
    WARPS: tl.constexpr, ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr,
    SIMT_K128_ORDER: tl.constexpr = False, EXACT_DIV: tl.constexpr = True,
    SCHEDULE: tl.constexpr = "v3",
    inject_result=None, output_row=0, UP_RANK: tl.constexpr = 0,
    DOWN_SCALE: tl.constexpr = 1., INJECT_IN_SCALE: tl.constexpr = 1.,
    INJECT_OUT_SCALE: tl.constexpr = 1.,
):
    """Project a consecutive tile of native rows into contiguous FP32 output."""
    tl.static_assert(K > 0 and K % 256 == 0)
    split_k: tl.constexpr = max(1, WARPS // TILE)
    rows: tl.constexpr = max(1, TILE // WARPS)
    tl.static_assert(WARPS * rows == TILE * split_k)
    tl.static_assert(split_k == 1 or (K % (512 * split_k) == 0))
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [1, 32], [WARPS, 1], [1, 0])
    warp = tle.gpu.set_layout(tl.arange(0, WARPS), tle.gpu.SlicedEncoding(1, layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 32), tle.gpu.SlicedEncoding(0, layout))[None, :]
    if SCHEDULE == "fp32_simt":
        tl.static_assert(EXACT_DIV)
        if K == 256:
            _iq4_k256_fp32_rows(source, weight, destination, warp, lane, rows,
                                ALIGNMENT, WIDE_SOURCE, inject_result, output_row,
                                UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)
        else:
            _iq4_pipelined_fp32_rows(source, weight, destination, warp, lane, K, rows, WARPS,
                                     split_k, ALIGNMENT, WIDE_SOURCE, inject_result, output_row,
                                     UP_RANK, DOWN_SCALE, INJECT_IN_SCALE, INJECT_OUT_SCALE)
    elif SCHEDULE == "chunked_cs":
        _iq4_chunked_cs_rows(source, weight, destination, warp, lane, layout, K, TILE, WARPS, rows,
                             split_k, ALIGNMENT, WIDE_SOURCE, EXACT_DIV)
    else:
        _iq4_dp4a_rows(source, weight, destination, warp, lane, layout, K, TILE, WARPS, rows, split_k,
                       ALIGNMENT, WIDE_SOURCE, SIMT_K128_ORDER, EXACT_DIV, SCHEDULE)


@triton.jit
def _iq4_chunked_cs_step(weight, row_id, block_base, total_blocks: tl.constexpr, CHUNK_BLOCKS: tl.constexpr,
                         lane, part, packed, scales, tables, ALIGNMENT: tl.constexpr):
    acc = 0.0
    for pair in tl.static_range(CHUNK_BLOCKS // 2):
        block = block_base + pair * 2 + (lane >> 4)
        active = block < total_blocks
        local_group = (pair * 2 + (lane >> 4)) * 8 + (part >> 1)
        x0, x1, x2, x3 = _iq4_activation_half(packed, local_group, part & 1)
        act_scale = tl.load(scales + local_group)
        s0, s1, w0, w1 = _iq4_fetch_pair(weight, row_id, lane, (block_base // 2) + pair,
                                         total_blocks, ALIGNMENT, True, active)
        dot, weight_scale = _iq4_dot_half(s0, s1, w0, w1, part >> 1, x0, x1, x2, x3, tables)
        acc += weight_scale * (dot.to(tl.float32) * act_scale)
    return acc


@triton.jit
def _iq4_chunked_cs_rows(source, weight, destination, warp, lane, layout: tl.constexpr, K: tl.constexpr,
                         TILE: tl.constexpr, WARPS: tl.constexpr, rows: tl.constexpr, split_k: tl.constexpr,
                         ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, EXACT_DIV: tl.constexpr):
    """Long-K IQ4_XS DP4A projection using a fixed 2.3 KB SMEM window (64 groups = 2048 K)."""
    tl.static_assert(split_k == 1 and (rows == 1 or rows == 2 or rows == 4))
    CHUNK_GROUPS: tl.constexpr = 64
    CHUNK_BLOCKS: tl.constexpr = CHUNK_GROUPS // 8
    groups: tl.constexpr = K // 32
    total_blocks: tl.constexpr = K // 256
    codes = tle.gpu.alloc((CHUNK_GROUPS * 8,), tl.uint32, nv_mma_shared_layout=False)
    ds = tle.gpu.alloc((CHUNK_GROUPS,), tl.float32, nv_mma_shared_layout=False)
    packed = tle.gpu.local_ptr(codes, (0,))
    scales = tle.gpu.local_ptr(ds, (0,))
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    row_base = warp * rows
    part = lane & 15
    a0 = tle.gpu.set_layout(tl.full((WARPS, 32), 0.0, tl.float32), layout)
    a1 = a0
    a2 = a0
    a3 = a0
    for chunk in tl.range(0, groups, CHUNK_GROUPS, loop_unroll_factor=1):
        _iq4_quantize(source, packed, scales, chunk, CHUNK_GROUPS, WARPS, K, WIDE_SOURCE, EXACT_DIV, True)
        tl.debug_barrier()
        block_base = chunk // 8
        a0 += _iq4_chunked_cs_step(weight, row_base, block_base, total_blocks, CHUNK_BLOCKS,
                                   lane, part, packed, scales, tables, ALIGNMENT)
        if rows >= 2:
            a1 += _iq4_chunked_cs_step(weight, row_base + 1, block_base, total_blocks, CHUNK_BLOCKS,
                                       lane, part, packed, scales, tables, ALIGNMENT)
        if rows >= 4:
            a2 += _iq4_chunked_cs_step(weight, row_base + 2, block_base, total_blocks, CHUNK_BLOCKS,
                                       lane, part, packed, scales, tables, ALIGNMENT)
            a3 += _iq4_chunked_cs_step(weight, row_base + 3, block_base, total_blocks, CHUNK_BLOCKS,
                                       lane, part, packed, scales, tables, ALIGNMENT)
        tl.debug_barrier()
    for shift in tl.static_range(5):
        a0 += _iq4_xor(a0, 16 >> shift)
    tl.store(destination + row_base + lane * 0, a0, lane == 0)
    if rows >= 2:
        for shift in tl.static_range(5):
            a1 += _iq4_xor(a1, 16 >> shift)
        tl.store(destination + row_base + 1 + lane * 0, a1, lane == 0)
    if rows >= 4:
        for shift in tl.static_range(5):
            a2 += _iq4_xor(a2, 16 >> shift)
            a3 += _iq4_xor(a3, 16 >> shift)
        tl.store(destination + row_base + 2 + lane * 0, a2, lane == 0)
        tl.store(destination + row_base + 3 + lane * 0, a3, lane == 0)


@triton.jit
def _iq4_dp4a_rows(source, weight, destination, warp, lane, layout: tl.constexpr, K: tl.constexpr,
                   TILE: tl.constexpr, WARPS: tl.constexpr, rows: tl.constexpr, split_k: tl.constexpr,
                   ALIGNMENT: tl.constexpr, WIDE_SOURCE: tl.constexpr, SIMT_K128_ORDER: tl.constexpr,
                   EXACT_DIV: tl.constexpr, SCHEDULE: tl.constexpr):

    groups: tl.constexpr = K // 32
    quant_groups: tl.constexpr = min(64, triton.next_power_of_2(groups))
    padded_groups: tl.constexpr = triton.next_power_of_2(groups)
    codes = tle.gpu.alloc((padded_groups * 8,), tl.uint32, nv_mma_shared_layout=False)
    ds = tle.gpu.alloc((padded_groups,), tl.float32, nv_mma_shared_layout=False)
    packed = tle.gpu.local_ptr(codes, (0,))
    scales = tle.gpu.local_ptr(ds, (0,))
    tables = (0xbfad9881, 0xf6eaddcf, 0x26190d01, 0x71594535)
    tl.static_assert(
        SCHEDULE == "v3" or SCHEDULE == "coalesced128" or (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc")
    )
    if SCHEDULE == "coalesced128":
        tl.static_assert(K == 2048 and split_k == 1 and SIMT_K128_ORDER)
    if (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc"):
        tl.static_assert((K == 256 or K % 512 == 0) and SIMT_K128_ORDER)
    row_base = (warp // split_k) * rows
    first_pair = (warp % split_k) * (triton.cdiv(K, 512) // split_k)
    k256_pairs: tl.constexpr = K == 256 and TILE >= 2 * WARPS and SIMT_K128_ORDER
    STREAMING: tl.constexpr = SCHEDULE != "pipelined_nc"
    prefetched = ()
    if SCHEDULE == "coalesced128":
        prefetched = _iq4_fetch_row(weight + row_base * 1088, lane, ALIGNMENT)
    elif k256_pairs:
        prefetched = _iq4_fetch_pair(weight, warp * (2 * (TILE // (2 * WARPS))) + (lane >> 4),
                                    lane, 0, 1, ALIGNMENT, STREAMING)
    elif (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc") and K != 256:
        prefetched = _iq4_fetch_pair(weight, row_base, lane, first_pair, K // 256, ALIGNMENT, STREAMING)
    for first in tl.range(0, groups, quant_groups, loop_unroll_factor=1):
        _iq4_quantize(source, packed, scales, first, quant_groups, WARPS, K, WIDE_SOURCE, EXACT_DIV)
    tl.debug_barrier()

    target = destination
    if split_k > 1:
        partials = tle.gpu.alloc((TILE * split_k,), tl.float32, nv_mma_shared_layout=False)
        target = tle.gpu.local_ptr(partials, (0,))
    if SCHEDULE == "coalesced128":
        _iq4_coalesced_rows(weight, destination, packed, scales, warp, lane, prefetched,
                            rows, WARPS, ALIGNMENT, tables)
    elif k256_pairs:
        _iq4_k256_rows(weight, destination, packed, scales, warp, lane, prefetched,
                       TILE // (2 * WARPS), ALIGNMENT, tables)
    elif (SCHEDULE == "pipelined_cs" or SCHEDULE == "pipelined_nc") and K != 256:
        _iq4_pipelined_rows(weight, target, packed, scales, warp, lane, prefetched, row_base,
                            first_pair, K, rows, split_k, ALIGNMENT, STREAMING, tables)
    else:
        _iq4_v3_rows(weight, target, packed, scales, warp, lane, layout, row_base, first_pair,
                     K, rows, WARPS, split_k, ALIGNMENT, SIMT_K128_ORDER, tables)
    if split_k > 1:
        tl.debug_barrier()
        writer = (warp == 0) & (lane < TILE)
        # The per-warp sums stay FP32 in shared memory. Widen the short
        # ordered merge so intermediate rounding does not compound across warps.
        result = tl.full((WARPS, 32), 0., tl.float64)
        result = tle.gpu.set_layout(result, layout)
        for part in tl.static_range(split_k):
            result += tl.load(target + lane * split_k + part + warp * 0, writer, 0.).to(tl.float64)
        tl.store(destination + lane + warp * 0, result.to(tl.float32), writer)


@triton.jit
def _iq4_v3_rows(weight, destination, packed, scales, warp, lane, layout: tl.constexpr, row_base, first_pair,
                 K: tl.constexpr, rows: tl.constexpr, WARPS: tl.constexpr, SPLIT_K: tl.constexpr,
                 ALIGNMENT: tl.constexpr, SIMT_K128_ORDER: tl.constexpr, tables):

    part = lane & 15
    for row in tl.static_range(rows):
        row_id = row_base + row
        accum = tle.gpu.set_layout(tl.full((WARPS, 32), 0, tl.float32), layout)
        compensation = accum
        for pair in tl.range(triton.cdiv(K, 512) // SPLIT_K, loop_unroll_factor=4 if K == 2048 else 1):
            block = 2 * (first_pair + pair) + (lane >> 4)
            active = block < K // 256
            group = tl.minimum(block, K // 256 - 1) * 8 + (part >> 1)
            x0, x1, x2, x3 = _iq4_activation_half(packed, group, part & 1)
            act_scale = tl.load(scales + group)
            offset = (row_id * (K // 256) + block) * 136
            dot, weight_scale = _iq4_step(weight, offset, part, active, x0, x1, x2, x3, tables, ALIGNMENT)
            if SIMT_K128_ORDER:
                # Adjacent lanes hold the two integer K16 halves of one K32 group.
                dot += _iq4_xor(dot, 1)
                partial = weight_scale * (dot.to(tl.float32) * act_scale)
                # Each eight-lane segment holds four groups in K order.
                k128 = partial + _iq4_xor(partial, 4)
                k128 += _iq4_xor(k128, 2)
                for first_lane in tl.static_range(0, 32, 8):
                    accum, compensation = _iq4_accumulate(
                        accum, compensation, _iq4_broadcast(k128, first_lane), K // 128 >= 32,
                    )
            else:
                accum += weight_scale * (dot.to(tl.float32) * act_scale)
        if not SIMT_K128_ORDER:
            for shift in tl.static_range(5):
                accum += _iq4_xor(accum, 16 >> shift)
        tl.store(destination + row_id * SPLIT_K + warp % SPLIT_K + lane * 0, accum, lane == 0)


