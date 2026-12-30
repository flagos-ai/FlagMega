# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generalized SM120 Split-KV GQA kernels with direct FP8 QMMA.16832 and NVFP4 epilogue."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flagmega.compiler.core.codegen.triton.kernels._shared.jit.nvidia.sm120 import pdl
from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm120.nvfp4_5d_epilogue import (
    nvfp4_quantize_group,
)


@triton.jit
def _copy_kv(source, dest, start, end, D: tl.constexpr, BN: tl.constexpr, BLOCK: tl.constexpr):
    col = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, BLOCK))
    row = start + tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(1, BLOCK))
    tle.gpu.copy(
        source + row[:, None] * D + col[None, :], dest, [BN, D],
        mask=row[:, None] < end, is_async=True,
    )
    tle.gpu.async_commit_group()


@triton.jit
def split_kv_gqa_partials_bf16(
    Q, IK, IV, CK, CV, PA, PM, PL, TASK,
    M: tl.constexpr, D: tl.constexpr, LC: tl.constexpr, LI: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr,
    SPLITS: tl.constexpr, SHARE_KV: tl.constexpr,
    EARLY_PREFIX: tl.constexpr, EARLY_RELEASE: tl.constexpr, PDL: tl.constexpr,
    SCALE: tl.constexpr = 0.0,
):
    """BF16 Split-KV GQA partials over prefix (LC) + local (LI) KV tokens."""
    Q_TILES: tl.constexpr = triton.cdiv(M, BM)
    PREFIX_TOKENS: tl.constexpr = triton.cdiv(LC, SPLITS - 1)
    tl.static_assert(PREFIX_TOKENS <= BN)
    q_tile = TASK % Q_TILES
    split = TASK // Q_TILES
    prefix = split < SPLITS - 1
    start = tl.where(prefix, split * PREFIX_TOKENS, 0)
    end = tl.where(prefix, tl.minimum(start + PREFIX_TOKENS, LC), LI)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    block: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [WM * WN, 1], [1, 0])
    shared: tl.constexpr = tle.gpu.swizzled_shared_layout(8, 1, 8, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    row = q_tile * BM + tl.arange(0, BM)
    qr = tle.gpu.set_layout(row, tle.gpu.SlicedEncoding(1, block))
    qd = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, block))
    q_smem = tle.gpu.alloc((BM, D), tl.bfloat16, layout=shared)
    k_smem = tle.gpu.alloc((BN, D), tl.bfloat16, layout=shared)
    v_smem = k_smem
    if not SHARE_KV:
        v_smem = tle.gpu.alloc((BN, D), tl.bfloat16, layout=shared)

    if PDL and EARLY_PREFIX:
        if EARLY_RELEASE:
            if prefix:
                _copy_kv(CK, k_smem, start, end, D, BN, block)
                if not SHARE_KV:
                    _copy_kv(CV, v_smem, start, end, D, BN, block)
        else:
            prefix_end = tl.where(prefix, end, 0)
            _copy_kv(CK, k_smem, start, prefix_end, D, BN, block)
            if not SHARE_KV:
                _copy_kv(CV, v_smem, start, prefix_end, D, BN, block)
    if PDL:
        pdl.wait()
        if EARLY_RELEASE:
            pdl.launch_dependents()
    if not (PDL and EARLY_PREFIX) or not prefix:
        _copy_kv(CK if prefix else IK, k_smem, start, end, D, BN, block)
        if not SHARE_KV:
            _copy_kv(CV if prefix else IV, v_smem, start, end, D, BN, block)
    tle.gpu.copy(Q + qr[:, None] * D + qd[None, :], q_smem, [BM, D], mask=qr[:, None] < M, is_async=True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)
    q = tle.gpu.set_layout(q_smem.load(), tle.gpu.DotOperandEncoding(0, mma, 2))
    scores = tl.dot(q, tl.trans(k_smem.load()), tle.gpu.set_layout(tl.zeros((BM, BN), tl.float32), mma))
    if SHARE_KV:
        tl.debug_barrier()
        _copy_kv(CV if prefix else IV, v_smem, start, end, D, BN, block)
    cols = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
    scores = tl.where(start + cols[None, :] < end, scores, float("-inf"))
    sm_scale: tl.constexpr = SCALE if SCALE > 0.0 else D ** -0.5
    scale: tl.constexpr = sm_scale * 1.4426950408889634
    m = tl.max(scores, 1) * scale
    safe_m = tl.where(start < end, m, 0.0)
    p = tl.math.exp2(tl.fma(scores, scale, -safe_m[:, None]))
    normalizer = tl.sum(p, 1)
    row = tle.gpu.set_layout(row, tle.gpu.SlicedEncoding(1, mma))
    offset = split * M + row
    tl.store(PM + offset, m, row < M)
    tl.store(PL + offset, normalizer, row < M)
    p_smem = tle.gpu.alloc((BM, BN), tl.bfloat16, layout=shared)
    p_smem.store(p.to(tl.bfloat16))
    p_dot = tle.gpu.set_layout(p_smem.load(), tle.gpu.DotOperandEncoding(0, mma, 2))
    if SHARE_KV:
        tle.gpu.async_wait_group(0)
    acc = tl.dot(p_dot, v_smem.load(), tle.gpu.set_layout(tl.zeros((BM, D), tl.float32), mma))
    d = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, mma))
    tl.store(PA + offset[:, None] * D + d[None, :], acc, row[:, None] < M)
    if PDL and not EARLY_RELEASE:
        pdl.launch_dependents()


@triton.jit
def _copy_fp8_tile(
    source, target, start, end, col_offset, D: tl.constexpr, ROWS: tl.constexpr,
    BLOCK: tl.constexpr, ASYNC: tl.constexpr,
):
    row = start + tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, BLOCK))
    col = col_offset + tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, BLOCK))
    ptr = source + row[:, None] * D + col[None, :]
    if ASYNC:
        tle.gpu.copy(ptr, target, [ROWS, 64], mask=row[:, None] < end, is_async=True)
    else:
        target.store(tl.load(ptr, row[:, None] < end, 0.0))


@triton.jit
def _copy_fp8_kv(
    K, V, k_tiles, v_tiles, start, end, D: tl.constexpr, BN: tl.constexpr,
    BLOCK: tl.constexpr, COL_V: tl.constexpr,
):
    D_TILES: tl.constexpr = D // 64
    for tile in tl.static_range(D_TILES):
        _copy_fp8_tile(K, k_tiles[tile], start, end, tile * 64, D, BN, BLOCK, True)
        _copy_fp8_tile(V, v_tiles[tile], start, end, tile * 64, D, BN, BLOCK, not COL_V)
    tle.gpu.async_commit_group()


@triton.jit
def split_kv_gqa_partials_fp8(
    Q, IK, IV, CK, CV, PA, PM, PL, TASK,
    M: tl.constexpr, D: tl.constexpr, LC: tl.constexpr, LI: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, WM: tl.constexpr, WN: tl.constexpr,
    SPLITS: tl.constexpr, COL_V: tl.constexpr, HALF_ACC: tl.constexpr,
    EARLY_PREFIX: tl.constexpr, EARLY_RELEASE: tl.constexpr, PDL: tl.constexpr,
    SCALE: tl.constexpr = 0.0,
):
    """Direct-FP8 QMMA.16832 Split-KV GQA partials for arbitrary D % 64 == 0."""
    tl.static_assert(D % 64 == 0)
    D_TILES: tl.constexpr = D // 64
    Q_TILES: tl.constexpr = triton.cdiv(M, BM)
    PREFIX_TOKENS: tl.constexpr = triton.cdiv(LC, SPLITS - 1)
    tl.static_assert(PREFIX_TOKENS <= BN)
    q_tile = TASK % Q_TILES
    split = TASK // Q_TILES
    prefix = split < SPLITS - 1
    start = tl.where(prefix, split * PREFIX_TOKENS, 0)
    end = tl.where(prefix, tl.minimum(start + PREFIX_TOKENS, LC), LI)
    mma: tl.constexpr = tle.gpu.MmaEncoding([2, 0], [WM, WN], [16, 8])
    block: tl.constexpr = tle.gpu.BlockEncoding([1, 16], [8, 4], [WM * WN, 1], [1, 0])
    shared: tl.constexpr = tle.gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    if COL_V:
        value_shared: tl.constexpr = tle.gpu.swizzled_shared_layout(
            16, 128 // BN, BN // 16, [0, 1], 1, [1, 1], [1, 1], [0, 1],
        )
    else:
        value_shared: tl.constexpr = shared
    q_tiles = ()
    k_tiles = ()
    v_tiles = ()
    for _ in tl.static_range(D_TILES):
        q_tiles += (tle.gpu.alloc((BM, 64), tl.float8e4nv, layout=shared),)
        k_tiles += (tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=shared),)
        v_tiles += (tle.gpu.alloc((BN, 64), tl.float8e4nv, layout=value_shared),)

    if PDL and EARLY_PREFIX:
        if EARLY_RELEASE:
            if prefix:
                _copy_fp8_kv(CK, CV, k_tiles, v_tiles, start, end, D, BN, block, COL_V)
        else:
            _copy_fp8_kv(CK, CV, k_tiles, v_tiles, start, tl.where(prefix, end, 0), D, BN, block, COL_V)
    if PDL:
        pdl.wait()
        if EARLY_RELEASE:
            pdl.launch_dependents()
    if not (PDL and EARLY_PREFIX) or not prefix:
        _copy_fp8_kv(CK if prefix else IK, CV if prefix else IV, k_tiles, v_tiles, start, end, D, BN, block, COL_V)
    for tile in tl.static_range(D_TILES):
        _copy_fp8_tile(Q, q_tiles[tile], q_tile * BM, M, tile * 64, D, BM, block, True)
    tle.gpu.async_commit_group()
    tle.gpu.async_wait_group(0)

    acc_ty: tl.constexpr = tl.float16 if HALF_ACC else tl.float32
    scores = tle.gpu.set_layout(tl.zeros((BM, BN), acc_ty), mma)
    for tile in tl.static_range(D_TILES):
        q = tle.gpu.set_layout(q_tiles[tile].load(), tle.gpu.DotOperandEncoding(0, mma, 4))
        scores = tl.dot(q, tl.trans(k_tiles[tile].load()), scores, out_dtype=acc_ty)
    cols = tle.gpu.set_layout(tl.arange(0, BN), tle.gpu.SlicedEncoding(0, mma))
    scores = tl.where(start + cols[None, :] < end, scores.to(tl.float32), float("-inf"))
    sm_scale: tl.constexpr = SCALE if SCALE > 0.0 else D ** -0.5
    scale: tl.constexpr = sm_scale * 1.4426950408889634
    m = tl.max(scores, 1) * scale
    safe_m = tl.where(start < end, m, 0.0)
    p = tl.math.exp2(tl.fma(scores, scale, 4.0 - safe_m[:, None]))
    row = q_tile * BM + tle.gpu.set_layout(tl.arange(0, BM), tle.gpu.SlicedEncoding(1, mma))
    offset = split * M + row
    tl.store(PM + offset, m, row < M)
    tl.store(PL + offset, tl.sum(p, 1), row < M)

    p_layout: tl.constexpr = tle.gpu.swizzled_shared_layout(
        16, 128 // BN, BN // 16, [1, 0], 1, [1, 1], [1, 1], [1, 0],
    )
    p_smem = tle.gpu.alloc((BM, BN), tl.float8e4nv, layout=p_layout)
    p_smem.store(p.to(tl.float8e4nv))
    p_dot = tle.gpu.set_layout(p_smem.load(), tle.gpu.DotOperandEncoding(0, mma, 4))
    for tile in tl.static_range(D_TILES):
        acc = tl.dot(
            p_dot, v_tiles[tile].load(), tle.gpu.set_layout(tl.zeros((BM, 64), acc_ty), mma),
            out_dtype=acc_ty,
        )
        d = tile * 64 + tle.gpu.set_layout(tl.arange(0, 64), tle.gpu.SlicedEncoding(0, mma))
        tl.store(PA + offset[:, None] * D + d[None, :], acc, row[:, None] < M)
    if PDL and not EARLY_RELEASE:
        pdl.launch_dependents()


@triton.jit
def split_kv_gqa_combine(
    PA, PM, PL, OUT, SCALES, TASK,
    M: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, WARPS: tl.constexpr,
    SPLIT_PARALLEL: tl.constexpr, MULTIPLIER: tl.constexpr, PDL: tl.constexpr,
    EARLY_RELEASE: tl.constexpr = False,
):
    """Combine Split-KV GQA partials with optional direct NVFP4 output epilogue."""
    SPLIT_TILE: tl.constexpr = triton.next_power_of_2(SPLITS)
    if SPLIT_PARALLEL:
        ROWS: tl.constexpr = 1
        warp_layout: tl.constexpr = [WARPS, 1, 1]
    else:
        ROWS: tl.constexpr = WARPS
        warp_layout: tl.constexpr = [1, WARPS, 1]
    block: tl.constexpr = tle.gpu.BlockEncoding([1, 1, 16], [2, 1, 16], warp_layout, [2, 0, 1])
    stats_block: tl.constexpr = tle.gpu.SlicedEncoding(2, block)
    out_block: tl.constexpr = tle.gpu.SlicedEncoding(0, block)
    split = tle.gpu.set_layout(tl.arange(0, SPLIT_TILE), tle.gpu.SlicedEncoding(1, stats_block))
    row = TASK * ROWS + tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(0, stats_block))
    d = tle.gpu.set_layout(tl.arange(0, D), tle.gpu.SlicedEncoding(0, out_block))
    offset = split[:, None] * M + row[None, :]
    valid = split[:, None] < SPLITS
    if PDL:
        if EARLY_RELEASE:
            pdl.launch_dependents()
        pdl.wait()
        if not EARLY_RELEASE:
            pdl.launch_dependents()
    m = tl.load(PM + offset, valid, float("-inf"))
    normalizer = tl.load(PL + offset, valid, 0.0)
    m_global = tl.max(m, 0)
    w = tl.where(normalizer > 0.0, tl.math.exp2(m - m_global[None, :]), 0.0)
    lw = tle.gpu.set_layout(normalizer * w, stats_block)
    denom = tle.gpu.set_layout(tl.sum(lw[:, :, None], 0), out_block)
    acc = tl.load(PA + offset[:, :, None] * D + d[None, None, :], valid[:, :, None], 0.0).to(tl.float32)
    weighted = tle.gpu.set_layout(acc * w[:, :, None], block)
    numer = tle.gpu.set_layout(tl.sum(weighted, 0), out_block)
    bf16 = (numer / denom).to(tl.bfloat16)
    if MULTIPLIER > 0.0:
        _store_nvfp4(OUT, SCALES, bf16, TASK * ROWS, D, ROWS, warp_layout, MULTIPLIER)
    else:
        out_row = tle.gpu.set_layout(row, tle.gpu.SlicedEncoding(1, out_block))
        tl.store(OUT + out_row[:, None] * D + d[None, :], bf16)


@triton.jit
def _store_nvfp4(
    OUT, SCALES, value, row_start, D: tl.constexpr, ROWS: tl.constexpr,
    WARPS: tl.constexpr, MULTIPLIER: tl.constexpr,
):
    packed, bits = nvfp4_quantize_group(value.to(tl.float32).reshape(ROWS, D // 16, 16), MULTIPLIER)
    layout: tl.constexpr = tle.gpu.SlicedEncoding(
        0, tle.gpu.BlockEncoding([1, 1, 8], [2, 1, 16], WARPS, [2, 0, 1]),
    )
    byte = tle.gpu.set_layout(tl.arange(0, D // 2), tle.gpu.SlicedEncoding(0, layout))
    row = row_start + tle.gpu.set_layout(tl.arange(0, ROWS), tle.gpu.SlicedEncoding(1, layout))
    address = row[:, None] * (D // 2) + byte[None, :]
    tl.store(OUT + address, packed)
    shifts = tl.broadcast_to(((byte[None, :] // 8) % 4) * 8, (ROWS, D // 2))
    shifts = tl.min(shifts.reshape(ROWS, D // 16, 8), 2)
    words = tl.sum((bits.to(tl.uint32) << shifts).reshape(ROWS, D // 64, 4), 2)
    offset = tl.min((address // 32).reshape(ROWS, D // 64, 32), 2)
    tl.store(SCALES.to(tl.pointer_type(tl.uint32)) + offset, words)
