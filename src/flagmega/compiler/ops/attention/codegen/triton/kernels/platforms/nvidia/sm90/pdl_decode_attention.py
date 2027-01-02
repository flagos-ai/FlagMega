# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper PDL singleton paged-attention decode with pre-wait prefix KV prefetch."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl


@triton.jit
def _pdl_decode_prefix(
    query_ptr,
    cache_ptr,
    pages_ptr,
    output_ptr,
    layer_id,
    pos,
    PREFETCH_N: tl.constexpr,
    LAYERS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    STORAGE_ROWS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WARPS: tl.constexpr,
):
    HEAD_GROUP: tl.constexpr = QUERY_HEADS // KV_HEADS
    STRIDE: tl.constexpr = KV_HEADS * HEAD_DIM
    VALUE_STRIDE: tl.constexpr = STORAGE_ROWS * STRIDE
    THREADS_D: tl.constexpr = min(32, HEAD_DIM // 8)
    THREADS_N: tl.constexpr = 32 // THREADS_D
    layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [THREADS_N, THREADS_D], [WARPS, 1], [1, 0])
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), tle.gpu.SlicedEncoding(0, layout))
    rows = tle.gpu.set_layout(tl.arange(0, BLOCK_N), tle.gpu.SlicedEncoding(1, layout))
    head = tl.program_id(0)
    kv_head = head // HEAD_GROUP
    kv_dims = kv_head * HEAD_DIM + dim

    first = tl.load(pages_ptr, eviction_policy="evict_last")
    first_base = (first.to(tl.int64) * LAYERS + layer_id) * (2 * VALUE_STRIDE)
    page = first
    if pos >= PAGE_SIZE:
        page = tl.load(pages_ptr + pos // PAGE_SIZE, eviction_policy="evict_last")
    current_base = (page.to(tl.int64) * LAYERS + layer_id) * (2 * VALUE_STRIDE)
    current_ptr = cache_ptr + current_base + (pos % PAGE_SIZE) * STRIDE + kv_dims

    prefix_rows = tle.gpu.set_layout(tl.arange(0, PREFETCH_N), tle.gpu.SlicedEncoding(1, layout))
    first_ptr = cache_ptr + first_base + prefix_rows[:, None] * STRIDE + kv_dims[None, :]
    first_keys = tl.load(first_ptr, prefix_rows[:, None] < pos, 0, eviction_policy="evict_last")
    first_values = tl.load(first_ptr + VALUE_STRIDE, prefix_rows[:, None] < pos, 0, eviction_policy="evict_last")

    tl.inline_asm_elementwise(
        "griddepcontrol.launch_dependents; mov.u32 $0, 0;",
        constraints="=r,~{memory}",
        args=[],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.inline_asm_elementwise(
        "griddepcontrol.wait; mov.u32 $0, 0;",
        constraints="=r,~{memory}",
        args=[],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )

    key = tl.load(current_ptr, eviction_policy="evict_last")
    value = tl.load(current_ptr + VALUE_STRIDE, eviction_policy="evict_last")
    query = tl.load(query_ptr + head * HEAD_DIM + dim, eviction_policy="evict_last").to(tl.float32)

    prefix_valid = prefix_rows < pos
    prefix_score = tl.sum(first_keys.to(tl.float32) * query[None, :], 1) * SCALE
    prefix_score = tl.where(prefix_valid, prefix_score, -float("inf"))
    self_score = tl.sum(query * key.to(tl.float32), 0) * SCALE
    maximum = tl.maximum(tl.max(prefix_score, 0), self_score)
    prefix_prob = tl.exp2((prefix_score - maximum) * 1.4426950408889634)
    self_prob = tl.exp2((self_score - maximum) * 1.4426950408889634)
    denom = tl.sum(prefix_prob, 0) + self_prob
    acc = tl.fma(value.to(tl.float32), self_prob, tl.sum(first_values.to(tl.float32) * prefix_prob[:, None], 0))

    for start in tl.range(PREFETCH_N, pos, BLOCK_N, num_stages=1):
        valid = start + rows < pos
        tile_page = first
        if start >= PAGE_SIZE:
            tile_page = tl.load(pages_ptr + start // PAGE_SIZE, eviction_policy="evict_last")
        offset = (tile_page.to(tl.int64) * LAYERS + layer_id) * (2 * VALUE_STRIDE)
        ptr = cache_ptr + offset + (start % PAGE_SIZE + rows[:, None]) * STRIDE + kv_dims[None, :]
        keys_raw = tl.load(ptr, valid[:, None], 0, eviction_policy="evict_last")
        values_raw = tl.load(ptr + VALUE_STRIDE, valid[:, None], 0, eviction_policy="evict_last")
        scores = tl.sum(keys_raw.to(tl.float32) * query[None, :], 1) * SCALE
        scores = tl.where(valid, scores, -float("inf"))
        new_m = tl.maximum(maximum, tl.max(scores, 0))
        alpha = tl.exp2((maximum - new_m) * 1.4426950408889634)
        prob = tl.exp2((scores - new_m) * 1.4426950408889634)
        denom = denom * alpha + tl.sum(prob, 0)
        acc = acc * alpha + tl.sum(values_raw.to(tl.float32) * prob[:, None], 0)
        maximum = new_m

    result = acc / denom
    tl.store(output_ptr + head * HEAD_DIM + dim, result.to(tl.bfloat16), eviction_policy="evict_last")


@triton.jit
def sm90_pdl_decode_attention(
    query_ptr,
    cache_ptr,
    lengths_ptr,
    pages_ptr,
    output_ptr,
    layer_id,
    LAYERS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    STORAGE_ROWS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    QUERY_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    WARPS: tl.constexpr,
):
    pos = tl.load(lengths_ptr) - 1
    if pos <= 64 or PAGE_SIZE < 128:
        _pdl_decode_prefix(
            query_ptr, cache_ptr, pages_ptr, output_ptr, layer_id, pos, 64,
            LAYERS, PAGE_SIZE, STORAGE_ROWS, KV_HEADS, QUERY_HEADS, HEAD_DIM, SCALE, BLOCK_N, WARPS,
        )
    elif pos <= 128 or PAGE_SIZE < 256:
        _pdl_decode_prefix(
            query_ptr, cache_ptr, pages_ptr, output_ptr, layer_id, pos, 128,
            LAYERS, PAGE_SIZE, STORAGE_ROWS, KV_HEADS, QUERY_HEADS, HEAD_DIM, SCALE, BLOCK_N, WARPS,
        )
    else:
        _pdl_decode_prefix(
            query_ptr, cache_ptr, pages_ptr, output_ptr, layer_id, pos, 256,
            LAYERS, PAGE_SIZE, STORAGE_ROWS, KV_HEADS, QUERY_HEADS, HEAD_DIM, SCALE, BLOCK_N, WARPS,
        )
