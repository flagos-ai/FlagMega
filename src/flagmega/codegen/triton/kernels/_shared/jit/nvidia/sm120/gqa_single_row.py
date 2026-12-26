# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-row GQA normalization, rotary embedding and paged attention."""

import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cuda import libdevice


@triton.jit
def _norm_rope(source, weight, cosine, sine, dim, ROUND_INTERMEDIATES: tl.constexpr,
               HEAD_DIM: tl.constexpr, ROTARY_DIM: tl.constexpr, EPSILON: tl.constexpr):
    value = tl.load(source + dim).to(tl.float32)
    weight_value = tl.load(weight + dim)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=0) * (1.0 / HEAD_DIM) + EPSILON)
    norm = value * inv_rms * weight_value

    rotated_dim = dim < ROTARY_DIM
    partner_dim = dim ^ (ROTARY_DIM // 2)
    partner = tl.load(source + partner_dim, rotated_dim, 0, cache_modifier=".ca").to(tl.float32)
    partner_weight = tl.load(weight + partner_dim, rotated_dim, 0, cache_modifier=".ca")
    partner_norm = partner * inv_rms * partner_weight
    if ROUND_INTERMEDIATES:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner_norm = partner_norm.to(tl.bfloat16).to(tl.float32)
    cos_value = tl.load(cosine + dim, rotated_dim, 0)
    sin_value = tl.load(sine + dim, rotated_dim, 0)
    rotated = tl.where(dim < ROTARY_DIM // 2, -partner_norm, partner_norm)
    rotary = libdevice.mul_rn(norm, cos_value) + libdevice.mul_rn(rotated, sin_value)
    result = tl.where(rotated_dim, rotary, norm)
    if ROUND_INTERMEDIATES:
        result = result.to(tl.bfloat16).to(tl.float32)
    return result

@triton.jit
def _page_base(table, logical_page, layer_id, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
               BLOCK_SIZE: tl.constexpr, KV_STRIDE: tl.constexpr):
    physical_page = tl.load(table + logical_page)
    physical_page = tl.minimum(tl.maximum(physical_page, 0), NUM_PAGES - 1).to(tl.int64)
    return (physical_page * NUM_LAYERS + layer_id) * (2 * BLOCK_SIZE * KV_STRIDE)

@triton.jit
def _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
                        BLOCK_SIZE: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr):
    KV_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    page = _page_base(table, pos // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, KV_STRIDE)
    return page + (pos % BLOCK_SIZE) * KV_STRIDE + kv_head * HEAD_DIM + dim

@triton.jit
def _paged_attn_gated(
    q, k_cur, v_cur, gate, out, cache, table, pos, layer_id, kv_head, dim,
    KV_LAYOUT: tl.constexpr, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
    BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, NUM_KV_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, SCALE: tl.constexpr,
):
    KV_STRIDE: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, KV_LAYOUT)
    row = tle.gpu.set_layout(tl.arange(0, BLOCK_N), row_layout)
    log2e: tl.constexpr = 1.4426950408889634
    value_stride: tl.constexpr = BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM

    # Seed the current row in registers. Only the split path reads it from
    # global memory, after the preceding launch has finished the KV update.
    score_cur = tl.sum(q * k_cur, axis=0) * SCALE
    row_max = tl.where(row == 0, score_cur, -float("inf"))
    row_sum = (row == 0).to(tl.float32)
    row_acc = tl.where(row[:, None] == 0, v_cur[None, :], 0.0)

    for start in tl.range(0, pos, BLOCK_N, num_stages=NUM_STAGES):
        # BLOCK_N divides the page size, so all rows in a tile share a page.
        page = _page_base(table, start // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, KV_STRIDE)
        valid = start + row < pos
        if CLAMPED_TILES:
            token = tl.minimum(start + row, pos - 1) % BLOCK_SIZE
            load_mask = tl.full((BLOCK_N,), True, tl.int1)
            load_mask = tle.gpu.set_layout(load_mask, row_layout)
        else:
            token = start % BLOCK_SIZE + row
            load_mask = valid
        key = cache + page + (token * KV_STRIDE)[:, None] + (kv_head * HEAD_DIM + dim)[None, :]
        k_tile = tl.load(key, load_mask[:, None], 0).to(tl.float32)
        if ISSUE_V_WITH_K:
            v_tile = tl.load(key + value_stride, load_mask[:, None], 0).to(tl.float32)
        score = tl.sum(k_tile * q[None, :], axis=1) * SCALE
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(row_max, score)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2((row_max - safe_max) * log2e)
        prob = tl.exp2((score - safe_max) * log2e)
        if not ISSUE_V_WITH_K:
            v_tile = tl.load(key + value_stride, load_mask[:, None], 0).to(tl.float32)
        # Clamped tiles reload a valid row in the tail, with zero probability.
        row_acc = row_acc * alpha[:, None] + prob[:, None] * v_tile
        row_sum = row_sum * alpha + prob
        row_max = new_max

    # All dot products above are warp-local. Merge the independent row
    # states once, after the last tile.
    final_max = tl.max(row_max, axis=0)
    row_weight = tl.exp2((row_max - final_max) * log2e)
    final_sum = tl.sum(row_sum * row_weight, axis=0)
    final_acc = tl.sum(row_acc * row_weight[:, None], axis=0)
    attn = final_acc / final_sum
    sigmoid = tl.sigmoid(tl.load(gate + dim).to(tl.float32))
    if ROUND_INTERMEDIATES:
        attn = attn.to(tl.bfloat16).to(tl.float32)
        sigmoid = sigmoid.to(tl.bfloat16).to(tl.float32)
    tl.store(out + dim, attn * sigmoid)

@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_decode_attn_fused(
    q_raw, gate, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    query_start_loc=None,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    kv_head = head // (NUM_Q_HEADS // NUM_KV_HEADS)
    pos = tl.load(seq_lens)

    q = _norm_rope(
        q_raw + head * HEAD_DIM, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
    )
    k = _norm_rope(
        k_raw + kv_head * HEAD_DIM, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
    )
    k = k.to(cache.dtype.element_ty)
    v = tl.load(v_raw + kv_head * HEAD_DIM + dim).to(cache.dtype.element_ty)
    if head % (NUM_Q_HEADS // NUM_KV_HEADS) == 0:
        offset = _current_key_offset(
            table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
        )
        tl.store(cache + offset, k)
        tl.store(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM, v)
    if head == 0:
        tl.store(slot_mapping, pos.to(tl.int64))
        if query_start_loc is not None:
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, 1)
    _paged_attn_gated(
        q,
        k.to(tl.float32),
        v.to(tl.float32),
        gate + head * HEAD_DIM,
        out + head * HEAD_DIM,
        cache,
        table,
        pos,
        layer_id,
        kv_head,
        dim,
        kv_layout,
        NUM_PAGES,
        NUM_LAYERS,
        BLOCK_N,
        NUM_STAGES,
        ISSUE_V_WITH_K,
        CLAMPED_TILES,
        ROUND_INTERMEDIATES,
        BLOCK_SIZE,
        NUM_KV_HEADS,
        HEAD_DIM,
        SCALE,
    )

@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_qk_norm_rope_kv_cache(
    q_raw, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, q_prepared, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    vec_layout: tl.constexpr = tle.gpu.BlockEncoding([HEAD_DIM // 32], [32], [1], [0])
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    if head < NUM_Q_HEADS:
        q = _norm_rope(
            q_raw + head * HEAD_DIM, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
        )
        tl.store(q_prepared + head * HEAD_DIM + dim, q)
    else:
        kv_head = head - NUM_Q_HEADS
        pos = tl.load(seq_lens)
        k = _norm_rope(
            k_raw + kv_head * HEAD_DIM, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES, HEAD_DIM, ROTARY_DIM, EPSILON
        )
        v = tl.load(v_raw + kv_head * HEAD_DIM + dim)
        offset = _current_key_offset(
            table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
        )
        tl.store(cache + offset, k)
        tl.store(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM, v)
        if kv_head == 0:
            tl.store(slot_mapping, pos.to(tl.int64))

@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_paged_attn_gated(
    q_prepared, gate, cache, seq_lens, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr = 24, NUM_KV_HEADS: tl.constexpr = 4,
    HEAD_DIM: tl.constexpr = 256, ROTARY_DIM: tl.constexpr = 64, BLOCK_SIZE: tl.constexpr = 256,
    SCALE: tl.constexpr = 0.0625, EPSILON: tl.constexpr = 1e-6,
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    head = tl.program_id(0)
    kv_head = head // (NUM_Q_HEADS // NUM_KV_HEADS)
    pos = tl.load(seq_lens)
    q = tl.load(q_prepared + head * HEAD_DIM + dim).to(tl.float32)
    offset = _current_key_offset(
        table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM
    )
    k = tl.load(cache + offset).to(tl.float32)
    v = tl.load(cache + offset + BLOCK_SIZE * NUM_KV_HEADS * HEAD_DIM).to(tl.float32)
    _paged_attn_gated(
        q, k, v, gate + head * HEAD_DIM, out + head * HEAD_DIM, cache, table, pos, layer_id,
        kv_head, dim, kv_layout, NUM_PAGES, NUM_LAYERS, BLOCK_N, NUM_STAGES,
        ISSUE_V_WITH_K, CLAMPED_TILES, ROUND_INTERMEDIATES, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM, SCALE,
    )
