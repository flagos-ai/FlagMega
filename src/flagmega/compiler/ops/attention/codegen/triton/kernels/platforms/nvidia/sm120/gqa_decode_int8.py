# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-invariant SM120 Split-K GQA INT8/BF16 paged FlashDecode kernel."""

from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from .flash_paged_int8 import _flash_accumulators, _flash_int8_loop, _quantize_query


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_split_k(
    q_ptr,
    cache_ptr,
    pages_ptr,
    slots_ptr,
    offsets_ptr,
    lengths_ptr,
    indices_ptr,
    out_m_ptr,
    out_l_ptr,
    out_acc_ptr,
    tokens,
    sequences,
    layer_id,
    index_width,
    index_row_stride,
    q_stride_t: tl.constexpr,
    q_stride_h: tl.constexpr,
    q_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    G_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORAGE_ROWS: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    PAGE_WIDTH: tl.constexpr,
    SCALE_LOG2: tl.constexpr,
    QUANTIZED_CACHE: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    IS_RAGGED: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    DOT_DTYPE: tl.constexpr,
):
    """Phase 1: Split-K GQA online softmax reading each KV head once across all G query heads."""
    token = tl.program_id(0)
    if token >= tokens:
        return
    kv_head = tl.program_id(1)
    split = tl.program_id(2)

    G: tl.constexpr = Q_HEADS // KV_HEADS
    g_offs = tl.arange(0, G_PAD)
    g_valid = g_offs < G
    q_heads_idx = kv_head * G + g_offs

    lo = 0
    if IS_RAGGED:
        hi = sequences
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            s_val = tl.load(offsets_ptr + mid)
            lo = tl.where(s_val <= token, mid, lo)
            hi = tl.where(s_val <= token, hi, mid)
        q_end = tl.load(offsets_ptr + lo + 1)
        kv_length = tl.load(lengths_ptr + lo)
        prefix = kv_length - q_end + token + 1
    else:
        base_pos = tl.load(slots_ptr).to(tl.int32)
        prefix = base_pos + token + 1

    kv_limit = tl.minimum(prefix, index_width) if HAS_INDICES else prefix
    total_tiles = tl.cdiv(kv_limit, BLOCK_KV)
    tiles_per_split = tl.maximum(1, tl.cdiv(total_tiles, NUM_SPLITS))
    tile_start = split * tiles_per_split
    tile_end = tl.minimum(tile_start + tiles_per_split, total_tiles)

    ml_base = (token.to(tl.int64) * Q_HEADS + q_heads_idx.to(tl.int64)) * NUM_SPLITS + split
    if tile_start >= total_tiles:
        tl.store(out_m_ptr + ml_base, tl.full((G_PAD,), -float("inf"), tl.float32), mask=g_valid)
        tl.store(out_l_ptr + ml_base, tl.zeros((G_PAD,), tl.float32), mask=g_valid)
        return

    dim = tl.arange(0, TILE_D)
    d_valid = dim < HEAD_DIM
    q_addr = (
        token.to(tl.int64) * q_stride_t
        + q_heads_idx[:, None].to(tl.int64) * q_stride_h
        + dim[None, :].to(tl.int64) * q_stride_d
    )
    q = tl.load(q_ptr + q_addr, mask=g_valid[:, None] & d_valid[None, :], other=0.0).to(DOT_DTYPE)

    m = tl.full((G_PAD,), -float("inf"), tl.float32)
    l_sum = tl.zeros((G_PAD,), tl.float32)
    acc = tl.zeros((G_PAD, TILE_D), tl.float32)

    col = tl.arange(0, BLOCK_KV)
    plane_stride: tl.constexpr = STORAGE_ROWS * KV_HEADS * HEAD_DIM
    k_scale_offset: tl.constexpr = BLOCK_SIZE * KV_HEADS * HEAD_DIM
    v_scale_offset: tl.constexpr = (STORAGE_ROWS + BLOCK_SIZE) * KV_HEADS * HEAD_DIM
    scales_per_row: tl.constexpr = HEAD_DIM // 64
    sc_col = tl.arange(0, scales_per_row)

    for kv_tile in tl.range(tile_start, tile_end, num_stages=NUM_STAGES):
        lane = kv_tile * BLOCK_KV + col
        if HAS_INDICES:
            lane_valid = lane < kv_limit
            pos = tl.load(
                indices_ptr + token.to(tl.int64) * index_row_stride + lane,
                mask=lane_valid,
                other=-1,
            )
            k_valid = lane_valid & (pos >= 0) & (pos < prefix)
        else:
            pos = lane
            k_valid = pos < prefix

        safe_pos = tl.where(k_valid, pos, 0)
        page = tl.load(pages_ptr + lo * PAGE_WIDTH + safe_pos // BLOCK_SIZE, mask=k_valid, other=0)
        plane = (page.to(tl.int64) * NUM_LAYERS + layer_id) * (2 * plane_stride)
        row_in_page = (safe_pos % BLOCK_SIZE) * KV_HEADS + kv_head
        row_base = plane + row_in_page.to(tl.int64) * HEAD_DIM
        kv_mask = k_valid[:, None] & d_valid[None, :]

        if QUANTIZED_CACHE:
            k_raw = tl.load(cache_ptr + row_base[:, None] + dim[None, :], mask=kv_mask, other=0)
            k_sc_base = (cache_ptr + plane + k_scale_offset).to(tl.pointer_type(tl.float16))
            sc_off = row_in_page[:, None] * scales_per_row + sc_col[None, :]
            k_sc = tl.load(k_sc_base[:, None] + sc_off, mask=k_valid[:, None], other=0.0).to(tl.float32)
            k = (
                k_raw.to(tl.int8, bitcast=True).reshape(BLOCK_KV, scales_per_row, 64).to(tl.float32)
                * k_sc[:, :, None]
            ).reshape(BLOCK_KV, TILE_D).to(DOT_DTYPE)
        else:
            k = tl.load(cache_ptr + row_base[:, None] + dim[None, :], mask=kv_mask, other=0.0).to(DOT_DTYPE)

        scores = tl.dot(q, tl.trans(k)) * SCALE_LOG2
        mask = g_valid[:, None] & k_valid[None, :]
        scores = tl.where(mask, scores, -float("inf"))
        new_m = tl.maximum(m, tl.max(scores, 1))
        safe_m = tl.where(new_m == -float("inf"), 0.0, new_m)
        alpha = tl.where(m == -float("inf"), 0.0, tl.math.exp2(m - safe_m))
        p = tl.where(mask, tl.math.exp2(scores - safe_m[:, None]), 0.0)
        l_sum = l_sum * alpha + tl.sum(p, 1)

        if QUANTIZED_CACHE:
            v_raw = tl.load(cache_ptr + row_base[:, None] + plane_stride + dim[None, :], mask=kv_mask, other=0)
            v_sc_base = (cache_ptr + plane + v_scale_offset).to(tl.pointer_type(tl.float16))
            sc_off_v = row_in_page[:, None] * scales_per_row + sc_col[None, :]
            v_sc = tl.load(v_sc_base[:, None] + sc_off_v, mask=k_valid[:, None], other=0.0).to(tl.float32)
            v = (
                v_raw.to(tl.int8, bitcast=True).reshape(BLOCK_KV, scales_per_row, 64).to(tl.float32)
                * v_sc[:, :, None]
            ).reshape(BLOCK_KV, TILE_D).to(DOT_DTYPE)
        else:
            v = tl.load(
                cache_ptr + row_base[:, None] + plane_stride + dim[None, :], mask=kv_mask, other=0.0,
            ).to(DOT_DTYPE)

        acc = tl.dot(p.to(DOT_DTYPE), v, acc * alpha[:, None])
        m = new_m

    tl.store(out_m_ptr + ml_base, m, mask=g_valid)
    tl.store(out_l_ptr + ml_base, l_sum, mask=g_valid)
    acc_base = ml_base[:, None] * HEAD_DIM + dim[None, :]
    tl.store(out_acc_ptr + acc_base, acc, mask=g_valid[:, None] & d_valid[None, :])


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_reduce(
    partial_m_ptr,
    partial_l_ptr,
    partial_acc_ptr,
    out_ptr,
    slots_ptr,
    offsets_ptr,
    lengths_ptr,
    tokens,
    sequences,
    index_width,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    out_stride_d: tl.constexpr,
    Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_D: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    HAS_INDICES: tl.constexpr,
    IS_RAGGED: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Phase 2: Exact log-sum-exp reduction across active KV splits."""
    token = tl.program_id(0)
    if token >= tokens:
        return
    head = tl.program_id(1)

    if IS_RAGGED:
        lo = 0
        hi = sequences
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            s_val = tl.load(offsets_ptr + mid)
            lo = tl.where(s_val <= token, mid, lo)
            hi = tl.where(s_val <= token, hi, mid)
        q_end = tl.load(offsets_ptr + lo + 1)
        kv_length = tl.load(lengths_ptr + lo)
        prefix = kv_length - q_end + token + 1
    else:
        base_pos = tl.load(slots_ptr).to(tl.int32)
        prefix = base_pos + token + 1

    kv_limit = tl.minimum(prefix, index_width) if HAS_INDICES else prefix
    total_tiles = tl.cdiv(kv_limit, BLOCK_KV)
    tiles_per_split = tl.maximum(1, tl.cdiv(total_tiles, NUM_SPLITS))
    active_splits = tl.minimum(NUM_SPLITS, tl.cdiv(total_tiles, tiles_per_split))

    s_offs = tl.arange(0, NUM_SPLITS)
    s_valid = s_offs < active_splits
    base_ml = (token.to(tl.int64) * Q_HEADS + head.to(tl.int64)) * NUM_SPLITS
    m_vals = tl.load(partial_m_ptr + base_ml + s_offs, mask=s_valid, other=-float("inf"))
    l_vals = tl.load(partial_l_ptr + base_ml + s_offs, mask=s_valid, other=0.0)

    m_max = tl.max(m_vals, 0)
    safe_m = tl.where(m_max == -float("inf"), 0.0, m_max)
    w_s = tl.where(s_valid & (l_vals > 0.0), tl.math.exp2(m_vals - safe_m), 0.0)
    l_total = tl.sum(l_vals * w_s, 0)
    inv_l = tl.where(l_total > 0.0, 1.0 / l_total, 0.0)

    dim = tl.arange(0, TILE_D)
    d_valid = dim < HEAD_DIM
    acc = tl.zeros((TILE_D,), tl.float32)
    for s in tl.range(0, active_splits):
        m_i = tl.load(partial_m_ptr + base_ml + s)
        l_i = tl.load(partial_l_ptr + base_ml + s)
        if l_i > 0.0:
            w_i = tl.math.exp2(m_i - safe_m)
            part = tl.load(partial_acc_ptr + (base_ml + s) * HEAD_DIM + dim, mask=d_valid, other=0.0)
            acc += part * w_i

    out_addr = (
        token.to(tl.int64) * out_stride_t
        + head.to(tl.int64) * out_stride_h
        + dim.to(tl.int64) * out_stride_d
    )
    tl.store(out_ptr + out_addr, (acc * inv_l).to(OUT_DTYPE), mask=d_valid)


@triton.jit
def _store_packed_partial(partial_m, partial_l, partial_acc, ml, valid, m, l_sum, acc, MMA: tl.constexpr):
    row: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    ml = gpu.set_layout(ml, row)
    valid = gpu.set_layout(valid, row)
    tl.store(partial_m + ml, m, valid)
    tl.store(partial_l + ml, l_sum, valid)
    col = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, MMA))
    for part in tl.static_range(4):
        tl.store(partial_acc + ml[:, None] * 256 + part * 64 + col[None, :], acc[part], valid[:, None])


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_packed_split_k(
    q_ptr, cache, pages, slots, offsets, lengths, partial_m, partial_l, partial_acc, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr,
):
    tl.static_assert(BM == 64 and BN == 64 and SPLITS == 36 and PAGE_SIZE % BN == 0 and BM % G == 0)
    Q_STEP: tl.constexpr = BM // G
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [4, 1], [16, 8])
    task = tl.program_id(0)
    kv_head = task % KV_HEADS
    split = task // KV_HEADS % SPLITS
    first = task // (KV_HEADS * SPLITS) * Q_STEP
    if first >= tokens:
        return
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    last = base + tl.minimum(first + Q_STEP, tokens)
    total_tiles = tl.cdiv(last, BN)
    row = tl.arange(0, BM)
    token = first + row // G
    head = kv_head * G + row % G
    valid = token < tokens
    ml = ((split * tokens + token) * (KV_HEADS * G) + head).to(tl.int64)
    m, l_sum, acc = _flash_accumulators(BM, MMA)
    if split < total_tiles:
        q_base = q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H
        q, q_sc = _quantize_query(q_base, valid, Q_STRIDE_D, SCALE_LOG2, BM, MMA)
        prefix = gpu.set_layout(base + token + 1, gpu.SlicedEncoding(1, MMA))
        m, l_sum, acc = _flash_int8_loop(
            cache, pages, layer, kv_head, split, total_tiles, prefix, last, q, q_sc, m, l_sum, acc,
            KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, STAGES, MMA, True, "evict_first", SPLITS,
        )
    _store_packed_partial(partial_m, partial_l, partial_acc, ml, valid, m, l_sum, acc, MMA)


@triton.jit(do_not_specialize=["tokens"])
def _gqa_decode_packed_values(
    partial_m, partial_l, partial_acc, tokens, token, head, col,
    Q_HEADS: tl.constexpr, SPLITS: tl.constexpr,
):
    ml = token * Q_HEADS + head
    stride = tokens * Q_HEADS
    peak = -float("inf")
    denom = 0.0
    acc = tl.zeros((32,), tl.float32)
    for split in tl.range(0, SPLITS):
        row = ml + split * stride
        local_l = tl.load(partial_l + row)
        if local_l > 0.0:
            local_m = tl.load(partial_m + row)
            product = tl.load(partial_acc + row * 256 + col)
            new_peak = tl.maximum(peak, local_m)
            alpha = tl.exp2(peak - new_peak)
            beta = tl.exp2(local_m - new_peak)
            denom = denom * alpha + local_l * beta
            acc = acc * alpha + product * beta
            peak = new_peak
    return acc / tl.where(denom > 0.0, denom, 1.0)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_packed_reduce(
    partial_m, partial_l, partial_acc, out, tokens,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    Q_HEADS: tl.constexpr, SPLITS: tl.constexpr,
):
    task = tl.program_id(0)
    token = task // (Q_HEADS * (256 // 32))
    if token >= tokens:
        return
    head = task // (256 // 32) % Q_HEADS
    col = (task % (256 // 32)) * 32 + tl.arange(0, 32)
    values = _gqa_decode_packed_values(partial_m, partial_l, partial_acc, tokens, token, head, col, Q_HEADS, SPLITS)
    tl.store(out + token * O_STRIDE_T + head * O_STRIDE_H + col * O_STRIDE_D, values)
