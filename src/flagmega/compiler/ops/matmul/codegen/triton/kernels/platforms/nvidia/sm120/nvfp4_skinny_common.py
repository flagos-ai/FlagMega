# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 Skinny-M (1 <= M <= 15) NVFP4 MMA and Row-M deferred-RMS helpers."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d import (
    load_scale_5d,
    load_scale_atoms,
    nvfp4_scale_offset,
)
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d_epilogue import (
    nvfp4_quantize_group,
)


@triton.constexpr_function
def chunk_layout(WARPS: tl.constexpr):
    return tle.gpu.BlockEncoding([1, 16], [4, 8], [WARPS, 1], [1, 0])


@triton.constexpr_function
def deferred_handoff_layout(BN: tl.constexpr, WARPS: tl.constexpr):
    if BN == 32:
        return tle.gpu.BlockEncoding([1, 16], [16 // WARPS, 2 * WARPS], [WARPS, 1], [1, 0])
    return chunk_layout(WARPS)


@triton.constexpr_function
def pdl_release_step(release, tile_count):
    if release.startswith("step:"):
        step = int(release.removeprefix("step:"))
        assert 0 <= step < tile_count, f"PDL release step {step} is outside {tile_count} MMA tiles"
        return step
    return -1


@triton.jit
def load_modulation(SCALE, SHIFT, col, SCALE_OFFSET: tl.constexpr = 1.0):
    scale = (tl.load(SCALE + col).to(tl.float32) + SCALE_OFFSET).to(tl.bfloat16).to(tl.float32)
    shift = tl.load(SHIFT + col).to(tl.float32)
    return scale, shift


@triton.jit
def deferred_modulation(SCALE, SHIFT, pid, BN: tl.constexpr, WARPS: tl.constexpr, SCALE_OFFSET: tl.constexpr = 1.0):
    layout: tl.constexpr = deferred_handoff_layout(BN, WARPS)
    col = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    return load_modulation(SCALE, SHIFT, pid * BN + col, SCALE_OFFSET)


@triton.jit
def weight_tile(
    W, WS, col, step, K: tl.constexpr, BK: tl.constexpr,
    TILE: tl.constexpr, SCALE_ROWS: tl.constexpr,
):
    byte = step * (BK // 2) + tl.arange(0, BK // 2)
    group = step * (BK // 16) + tl.arange(0, BK // 16)
    w = tl.load(W + col[:, None] * (K // 2) + byte[None, :], eviction_policy="evict_first")
    if TILE >= 16 and TILE <= SCALE_ROWS:
        base = tl.min(col, 0)
        sb = load_scale_5d(WS, base, step, K, BK, SCALE_ROWS, TILE, "evict_first")
    elif SCALE_ROWS and TILE > SCALE_ROWS:
        base = tl.min(col, 0)
        sb = load_scale_atoms(WS, base, step, TILE, K, BK, SCALE_ROWS, TILE, "evict_first")
    else:
        offset = nvfp4_scale_offset(col[:, None], group[None, :], K // 16, SCALE_ROWS)
        sb = tl.load(WS + offset, eviction_policy="evict_first").to(tl.float8e4nv, bitcast=True)
    return w, sb


@triton.jit
def prefetch_weights(
    W, WS, col, first, K: tl.constexpr, BK: tl.constexpr, SCALE_ROWS: tl.constexpr,
    STRIDE: tl.constexpr = 64,
):
    byte = first * (BK // 2) + tl.arange(0, triton.cdiv(BK // 2, STRIDE)) * STRIDE
    pdl.prefetch_immutable(W + col[:, None] * (K // 2) + byte[None, :])
    scale = nvfp4_scale_offset(col, first * (BK // 16), K // 16, SCALE_ROWS)
    pdl.prefetch_immutable(WS + scale)


@triton.jit
def quantized_chunk(value, base, multiplier, CHUNK: tl.constexpr, WARPS: tl.constexpr):
    packed, scale = nvfp4_quantize_group(value.to(tl.float32).reshape(16, CHUNK // 16, 16), multiplier)
    q_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [4, 8], [WARPS, 1], [1, 0])
    groups: tl.constexpr = tle.gpu.BlockEncoding([1, 1, 16], [4, 8, 1], [WARPS, 1, 1], [2, 1, 0])
    s_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, groups)
    q_row = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, q_layout))
    s_row = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, s_layout))
    byte = base // 2 + tle.gpu.set_layout(tl.arange(0, CHUNK // 2), tle.gpu.SlicedEncoding(0, q_layout))
    group = base // 16 + tle.gpu.set_layout(tl.arange(0, CHUNK // 16), tle.gpu.SlicedEncoding(0, s_layout))
    return packed, scale, q_row, byte, s_row, group


@triton.jit
def store_deferred_handoff(
    OUT, Q, S, PSQ, value, SCALE, SHIFT, scale, shift, pid, row, col,
    M: tl.constexpr, N: tl.constexpr, BN: tl.constexpr, WARPS: tl.constexpr,
    SCALE_OFFSET: tl.constexpr = 1.0,
):
    """Store BF16 hidden output, per-tile partial sum-of-squares, and Row-M deferred NVFP4 handoff."""
    tl.static_assert(M < 16 and N % BN == 0 and BN % 16 == 0)
    tl.store(OUT + row[:, None] * N + pid * BN + col[None, :], value, row[:, None] < M)
    shared = tle.gpu.alloc((16, BN), tl.bfloat16, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(shared, (row[:, None], col[None, :]), shape=(16, BN)), value)
    tl.debug_barrier()
    layout: tl.constexpr = deferred_handoff_layout(BN, WARPS)
    r = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, layout))
    c = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, layout))
    x = tl.load(tle.gpu.local_ptr(shared, (r[:, None], c[None, :]), shape=(16, BN))).to(tl.float32)
    if BN == 32:
        groups: tl.constexpr = tle.gpu.BlockEncoding(
            [1, 1, 16], [16 // WARPS, 2 * WARPS, 1], [WARPS, 1, 1], [2, 1, 0],
        )
    else:
        groups: tl.constexpr = tle.gpu.BlockEncoding([1, 1, 16], [4, 8, 1], [WARPS, 1, 1], [2, 1, 0])
    grouped = tle.gpu.set_layout((x * x).reshape(16, BN // 16, 16), groups)
    row_psq = tl.sum(tl.sum(grouped, 2), 1)
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, tle.gpu.SlicedEncoding(2, groups))
    pr = tle.gpu.set_layout(tl.arange(0, 16), row_layout)
    tl.store(PSQ + pr * (N // BN) + pid, row_psq, pr < M)
    if Q is not None:
        if scale is None:
            scale, shift = load_modulation(SCALE, SHIFT, pid * BN + c, SCALE_OFFSET)
        operand = tl.where(r[:, None] < M, x * scale[None, :], tl.where(r[:, None] == M, shift[None, :], 0.0))
        if BN == 32:
            packed, bits = nvfp4_quantize_group(tle.gpu.set_layout(operand.reshape(16, 2, 16), groups), 1.0)
            q_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [16 // WARPS, 2 * WARPS], [WARPS, 1], [1, 0])
            qr = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, q_layout))
            byte = tle.gpu.set_layout(tl.arange(0, BN // 2), tle.gpu.SlicedEncoding(0, q_layout))
            tl.store(Q + qr[:, None] * (N // 2) + pid * (BN // 2) + byte[None, :], packed, qr[:, None] <= M)
            s_layout: tl.constexpr = tle.gpu.SlicedEncoding(2, groups)
            group = tle.gpu.set_layout(tl.arange(0, 2), tle.gpu.SlicedEncoding(0, s_layout))
            word = tl.sum(bits.to(tl.uint32) << (group[None, :] * 8), 1)
            tl.store(S.to(tl.pointer_type(tl.uint16)) + pr * (N // BN) + pid, word.to(tl.uint16), pr <= M)
        else:
            packed, bits, qr, byte, sr, _ = quantized_chunk(operand, pid * BN, 1.0, BN, WARPS)
            tl.store(Q + qr[:, None] * (N // 2) + byte[None, :], packed, qr[:, None] <= M)
            transposed = tle.gpu.alloc((16,), tl.uint8, nv_mma_shared_layout=False)
            tl.store(tle.gpu.local_ptr(transposed, (sr,)), tl.sum(bits.to(tl.uint32), 1).to(tl.uint8))
            tl.debug_barrier()
            contiguous: tl.constexpr = tle.gpu.BlockEncoding([16], [32], [WARPS], [0])
            rows = tle.gpu.set_layout(tl.arange(0, 16), contiguous)
            scales = tl.load(tle.gpu.local_ptr(transposed, (rows,)))
            tl.store(S + pid * 16 + rows, scales)


@triton.jit
def stream_packed_mma(
    A, AS, W, WS, first, col, M: tl.constexpr, K: tl.constexpr, SLICE: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr, STAGES: tl.constexpr, WARPS: tl.constexpr,
    SCALE_ROWS: tl.constexpr, TRANSPOSE_SCALES: tl.constexpr = False,
    PDL: tl.constexpr = False, RELEASE_STEP: tl.constexpr = -1,
):
    row = tl.arange(0, 16)
    if TRANSPOSE_SCALES:
        smem_scales = tle.gpu.alloc((K // 16, 16), tl.uint8, nv_mma_shared_layout=False)
        source = AS + tl.arange(0, K // 16)[:, None] * 16 + row[None, :]
        tle.gpu.copy(source, smem_scales, [K // 16, 16], is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tl.debug_barrier()
    scale_layout: tl.constexpr = tle.gpu.BlockEncoding([1, BK // 16], [16, 2], [1, WARPS], [1, 0])
    sr = tle.gpu.set_layout(row, tle.gpu.SlicedEncoding(1, scale_layout))
    sg = tle.gpu.set_layout(tl.arange(0, BK // 16), tle.gpu.SlicedEncoding(0, scale_layout))
    acc = tl.zeros((16, BN), tl.float32)
    for tile in tl.range(SLICE // BK, num_stages=STAGES):
        if PDL and RELEASE_STEP >= 0 and tile == RELEASE_STEP:
            pdl.launch_dependents()
        step = first + tile
        byte = step * (BK // 2) + tl.arange(0, BK // 2)
        a = tl.load(A + row[:, None] * (K // 2) + byte[None, :], row[:, None] < M, 0)
        group = step * (BK // 16) + sg
        if TRANSPOSE_SCALES:
            sa = tl.load(tle.gpu.local_ptr(smem_scales, (group[None, :], sr[:, None]), shape=(16, BK // 16)))
        else:
            sa = tl.load(AS + sr[:, None] * (K // 16) + group[None, :], sr[:, None] < M, 0)
        w, ws = weight_tile(W, WS, col, step, K, BK, BN, SCALE_ROWS)
        acc = tl.dot_scaled(a, sa.to(tl.float8e4nv, bitcast=True), "e2m1", tl.trans(w), ws, "e2m1", acc)
    return acc


@triton.jit
def deferred_inverse_smem(
    PSQ, M: tl.constexpr, K: tl.constexpr, WARPS: tl.constexpr,
    GROUPS: tl.constexpr, EPSILON: tl.constexpr = 1e-6,
):
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 4], [4, 8], [WARPS, 1], [1, 0])
    r = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, layout))
    group = tle.gpu.set_layout(tl.arange(0, GROUPS), tle.gpu.SlicedEncoding(0, layout))
    parts = tl.load(PSQ + r[:, None] * GROUPS + group[None, :], r[:, None] < M, 0.0)
    inv = tl.rsqrt(tl.sum(parts, 1) * (1.0 / K) + EPSILON)
    shared = tle.gpu.alloc((16,), tl.float32, nv_mma_shared_layout=False)
    tl.store(tle.gpu.local_ptr(shared, (r,)), inv)
    return shared


@triton.jit
def combine_deferred_rms(shared, acc, M: tl.constexpr, BN: tl.constexpr, WARPS: tl.constexpr):
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS], [16, 8])
    row = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, mma))
    shift = tl.sum(tl.where(row[:, None] == M, acc, 0.0), 0)
    inverse = tl.load(tle.gpu.local_ptr(shared, (row,)))
    return (acc * inverse[:, None] + shift[None, :]).reshape(16, BN, 2)


@triton.jit
def paired_coordinates(BN: tl.constexpr, WARPS: tl.constexpr):
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [1, WARPS], [16, 8])
    row = tle.gpu.set_layout(tl.arange(0, 16), tle.gpu.SlicedEncoding(1, mma))
    col = tle.gpu.set_layout(tl.arange(0, BN * 2), tle.gpu.SlicedEncoding(0, mma))
    rows = row[:, None] + tl.full((16, 2 * BN), 0, tl.int32)
    cols = col[None, :] + tl.full((16, 2 * BN), 0, tl.int32)
    rows, _ = tl.split(rows.reshape(16, BN, 2))
    cols, _ = tl.split((cols // 2).reshape(16, BN, 2))
    return rows, cols
