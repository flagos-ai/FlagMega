# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Batch-one GQA decode for 24 query heads, four KV heads, and D=256."""

from dataclasses import dataclass

import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.language.extra.cuda import libdevice

from flagmega.codegen.triton.gqa_decode_attn_metadata import (
    MULTIROW_CONFIGS as MULTIROW_DEFAULT_CONFIGS,
    MultiRowDecodeConfig,
    SM120_GQA_DECODE_IMPLEMENTATION,
)


@dataclass(frozen=True)
class DecodeConfig:
    block_n: int
    num_warps: int
    num_stages: int
    issue_v_with_k: bool
    maxnreg: int | None
    clamped_tiles: bool = False
    variant: str = "1launch"


DEFAULT_CONFIG = DecodeConfig(**SM120_GQA_DECODE_IMPLEMENTATION.parameters)


@triton.jit
def _norm_rope(source, weight, cosine, sine, dim, ROUND_INTERMEDIATES: tl.constexpr):
    value = tl.load(source + dim).to(tl.float32)
    weight_value = tl.load(weight + dim)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=0) * (1.0 / 256) + 1.0e-6)
    norm = value * inv_rms * weight_value

    rotated_dim = dim < 64
    partner_dim = dim ^ 32
    partner = tl.load(source + partner_dim, rotated_dim, 0, cache_modifier=".ca").to(tl.float32)
    partner_weight = tl.load(weight + partner_dim, rotated_dim, 0, cache_modifier=".ca")
    partner_norm = partner * inv_rms * partner_weight
    if ROUND_INTERMEDIATES:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner_norm = partner_norm.to(tl.bfloat16).to(tl.float32)
    cos_value = tl.load(cosine + dim, rotated_dim, 0)
    sin_value = tl.load(sine + dim, rotated_dim, 0)
    rotated = tl.where(dim < 32, -partner_norm, partner_norm)
    rotary = libdevice.mul_rn(norm, cos_value) + libdevice.mul_rn(rotated, sin_value)
    result = tl.where(rotated_dim, rotary, norm)
    if ROUND_INTERMEDIATES:
        result = result.to(tl.bfloat16).to(tl.float32)
    return result


@triton.jit
def _page_base(table, logical_page, layer_id, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr):
    physical_page = tl.load(table + logical_page)
    physical_page = tl.minimum(tl.maximum(physical_page, 0), NUM_PAGES - 1).to(tl.int64)
    return (physical_page * NUM_LAYERS + layer_id) * (2 * 256 * 1024)


@triton.jit
def _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr):
    page = _page_base(table, pos // 256, layer_id, NUM_PAGES, NUM_LAYERS)
    return page + (pos % 256) * 1024 + kv_head * 256 + dim


@triton.jit
def _paged_attn_gated(
    q, k_cur, v_cur, gate, out, cache, table, pos, layer_id, kv_head, dim,
    KV_LAYOUT: tl.constexpr, NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr,
    BLOCK_N: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
):
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, KV_LAYOUT)
    row = tle.gpu.set_layout(tl.arange(0, BLOCK_N), row_layout)
    scale: tl.constexpr = 0.0625
    log2e: tl.constexpr = 1.4426950408889634
    value_stride: tl.constexpr = 256 * 1024

    # Seed the current row in registers. Only the split path reads it from
    # global memory, after the preceding launch has finished the KV update.
    score_cur = tl.sum(q * k_cur, axis=0) * scale
    row_max = tl.where(row == 0, score_cur, -float("inf"))
    row_sum = (row == 0).to(tl.float32)
    row_acc = tl.where(row[:, None] == 0, v_cur[None, :], 0.0)

    for start in tl.range(0, pos, BLOCK_N, num_stages=NUM_STAGES):
        # BLOCK_N divides the page size, so all rows in a tile share a page.
        page = _page_base(table, start // 256, layer_id, NUM_PAGES, NUM_LAYERS)
        valid = start + row < pos
        if CLAMPED_TILES:
            token = tl.minimum(start + row, pos - 1) % 256
            load_mask = tl.full((BLOCK_N,), True, tl.int1)
            load_mask = tle.gpu.set_layout(load_mask, row_layout)
        else:
            token = start % 256 + row
            load_mask = valid
        key = cache + page + (token * 1024)[:, None] + (kv_head * 256 + dim)[None, :]
        k_tile = tl.load(key, load_mask[:, None], 0).to(tl.float32)
        if ISSUE_V_WITH_K:
            v_tile = tl.load(key + value_stride, load_mask[:, None], 0).to(tl.float32)
        score = tl.sum(k_tile * q[None, :], axis=1) * scale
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
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, 256), vec_layout)
    head = tl.program_id(0)
    kv_head = head // 6
    pos = tl.load(seq_lens)

    q = _norm_rope(q_raw + head * 256, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES)
    k = _norm_rope(k_raw + kv_head * 256, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES)
    k = k.to(cache.dtype.element_ty)
    v = tl.load(v_raw + kv_head * 256 + dim).to(cache.dtype.element_ty)
    if head % 6 == 0:
        offset = _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS)
        tl.store(cache + offset, k)
        tl.store(cache + offset + 256 * 1024, v)
    if head == 0:
        tl.store(slot_mapping, pos.to(tl.int64))
        if query_start_loc is not None:
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, 1)
    _paged_attn_gated(
        q, k.to(tl.float32), v.to(tl.float32), gate + head * 256, out + head * 256,
        cache, table, pos, layer_id, kv_head, dim, kv_layout, NUM_PAGES, NUM_LAYERS,
        BLOCK_N, NUM_STAGES, ISSUE_V_WITH_K, CLAMPED_TILES, ROUND_INTERMEDIATES,
    )


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_qk_norm_rope_kv_cache(
    q_raw, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, q_prepared, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
):
    vec_layout: tl.constexpr = tle.gpu.BlockEncoding([8], [32], [1], [0])
    dim = tle.gpu.set_layout(tl.arange(0, 256), vec_layout)
    head = tl.program_id(0)
    if head < 24:
        q = _norm_rope(q_raw + head * 256, q_weight, cosine, sine, dim, ROUND_INTERMEDIATES)
        tl.store(q_prepared + head * 256 + dim, q)
    else:
        kv_head = head - 24
        pos = tl.load(seq_lens)
        k = _norm_rope(k_raw + kv_head * 256, k_weight, cosine, sine, dim, ROUND_INTERMEDIATES)
        v = tl.load(v_raw + kv_head * 256 + dim)
        offset = _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS)
        tl.store(cache + offset, k)
        tl.store(cache + offset + 256 * 1024, v)
        if kv_head == 0:
            tl.store(slot_mapping, pos.to(tl.int64))


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_paged_attn_gated(
    q_prepared, gate, cache, seq_lens, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
):
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, 256), vec_layout)
    head = tl.program_id(0)
    kv_head = head // 6
    pos = tl.load(seq_lens)
    q = tl.load(q_prepared + head * 256 + dim).to(tl.float32)
    offset = _current_key_offset(table, pos, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS)
    k = tl.load(cache + offset).to(tl.float32)
    v = tl.load(cache + offset + 256 * 1024).to(tl.float32)
    _paged_attn_gated(
        q, k, v, gate + head * 256, out + head * 256, cache, table, pos, layer_id,
        kv_head, dim, kv_layout, NUM_PAGES, NUM_LAYERS, BLOCK_N, NUM_STAGES,
        ISSUE_V_WITH_K, CLAMPED_TILES, ROUND_INTERMEDIATES,
    )


@triton.jit
def _norm_rope_hoisted(source, weight, partner_weight, cosine, sine, dim, active,
                       ROUND_INTERMEDIATES: tl.constexpr):
    x = tl.load(source + dim, active, 0).to(tl.float32)
    partner = tl.load(source + (dim ^ 32), active & (dim < 64), 0, cache_modifier=".ca").to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 256) + 1.0e-6)
    norm = x * inv_rms * weight
    partner = partner * inv_rms * partner_weight
    if ROUND_INTERMEDIATES:
        norm = norm.to(tl.bfloat16).to(tl.float32)
        partner = partner.to(tl.bfloat16).to(tl.float32)
    rotated = tl.where(dim < 32, -partner, partner)
    rotary = libdevice.mul_rn(norm, cosine) + libdevice.mul_rn(rotated, sine)
    result = tl.where(dim < 64, rotary, norm)
    if ROUND_INTERMEDIATES:
        result = result.to(tl.bfloat16).to(tl.float32)
    return result


@triton.jit
def _gqa_score(q, key, valid):
    score = tl.sum(q.to(tl.float32)[None, :] * key, axis=1) * 0.0625
    return tl.where(valid, score, -float("inf"))


@triton.jit
def _online_update_step(state, score, value):
    maximum, denominator, accumulator = state
    log2e: tl.constexpr = 1.4426950408889634
    new_max = tl.maximum(maximum, score)
    safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
    alpha = tl.exp2((maximum - safe_max) * log2e)
    prob = tl.exp2((score - safe_max) * log2e)
    return (new_max, denominator * alpha + prob,
            accumulator * alpha[:, None] + prob[:, None] * value)


@triton.jit
def _epilogue_store(state, gate, out, dim, ROUND_INTERMEDIATES: tl.constexpr):
    maximum, denominator, accumulator = state
    final_max = tl.max(maximum, axis=0)
    weights = tl.exp2((maximum - final_max) * 1.4426950408889634)
    attn = tl.sum(accumulator * weights[:, None], axis=0) / tl.sum(denominator * weights, axis=0)
    sigmoid = tl.sigmoid(tl.load(gate + dim).to(tl.float32))
    if ROUND_INTERMEDIATES:
        attn = attn.to(tl.bfloat16).to(tl.float32)
        sigmoid = sigmoid.to(tl.bfloat16).to(tl.float32)
    tl.store(out + dim, attn * sigmoid)


@triton.jit(do_not_specialize=["layer_id"])
def flagmega_main_gqa_decode_attn_fused_m(
    q_raw, gate, k_raw, v_raw, q_weight, k_weight, cosine, sine,
    cache, seq_lens, slot_mapping, table, out, layer_id,
    NUM_PAGES: tl.constexpr, NUM_LAYERS: tl.constexpr, ROWS: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr, ROWS_PER_CTA: tl.constexpr, NUM_WARPS: tl.constexpr,
    KV_UNROLL: tl.constexpr, NUM_STAGES: tl.constexpr, ISSUE_V_WITH_K: tl.constexpr,
    Q_IN_BF16: tl.constexpr, CLAMPED_TILES: tl.constexpr, ROUND_INTERMEDIATES: tl.constexpr,
    query_start_loc=None,
):
    Q_TILE: tl.constexpr = HEADS_PER_CTA * ROWS_PER_CTA
    BLOCK_N: tl.constexpr = NUM_WARPS * KV_UNROLL
    VALUE_STRIDE: tl.constexpr = 256 * 1024
    tl.static_assert(2 <= ROWS and ROWS <= 6)
    tl.static_assert(6 % HEADS_PER_CTA == 0 and 2 <= Q_TILE and Q_TILE <= 6)
    tl.static_assert(256 % BLOCK_N == 0)
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 8], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, 256), vec_layout)
    warp_row = tle.gpu.set_layout(tl.arange(0, NUM_WARPS), row_layout)
    q_head_base = tl.program_id(0) * HEADS_PER_CTA
    kv_head = q_head_base // 6
    row_base = tl.program_id(1) * ROWS_PER_CTA
    pos = tl.load(seq_lens)
    if (q_head_base == 0) & (row_base == 0):
        tl.store(slot_mapping, pos.to(tl.int64))
        if query_start_loc is not None:
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, ROWS)

    q_scale = tl.load(q_weight + dim)
    q_partner_scale = tl.load(q_weight + (dim ^ 32), dim < 64, 0)
    queries = ()
    for r in tl.static_range(ROWS_PER_CTA):
        t = row_base + r
        active = t < ROWS
        cos = tl.load(cosine + t * 64 + dim, active & (dim < 64), 0)
        sin = tl.load(sine + t * 64 + dim, active & (dim < 64), 0)
        for h in tl.static_range(HEADS_PER_CTA):
            offset = (t * 24 + q_head_base + h) * 256
            q = _norm_rope_hoisted(q_raw + offset, q_scale, q_partner_scale, cos, sin,
                                   dim, active, ROUND_INTERMEDIATES)
            if Q_IN_BF16 and ROUND_INTERMEDIATES:
                q = q.to(tl.bfloat16)
            queries += (q,)

    empty_max = tle.gpu.set_layout(tl.full((NUM_WARPS,), -float("inf"), tl.float32), row_layout)
    empty_sum = tle.gpu.set_layout(tl.full((NUM_WARPS,), 0.0, tl.float32), row_layout)
    empty_acc = tle.gpu.set_layout(tl.full((NUM_WARPS, 256), 0.0, tl.float32), kv_layout)
    states = ()
    for i in tl.static_range(Q_TILE):
        states += ((empty_max, empty_sum, empty_acc),)

    # Every tile reads the new rows from the input. Only its first head group
    # writes its row tile to the cache, so no CTA depends on another CTA's stores.
    k_scale = tl.load(k_weight + dim)
    k_partner_scale = tl.load(k_weight + (dim ^ 32), dim < 64, 0)
    for s in tl.static_range(ROWS):
        if s < row_base + ROWS_PER_CTA:
            cos = tl.load(cosine + s * 64 + dim, dim < 64, 0)
            sin = tl.load(sine + s * 64 + dim, dim < 64, 0)
            offset = (s * 4 + kv_head) * 256
            k = _norm_rope_hoisted(k_raw + offset, k_scale, k_partner_scale, cos, sin,
                                   dim, True, ROUND_INTERMEDIATES).to(cache.dtype.element_ty)
            v = tl.load(v_raw + offset + dim).to(cache.dtype.element_ty)
            if (q_head_base % 6 == 0) & (s >= row_base):
                kv_offset = _current_key_offset(table, pos + s, layer_id, kv_head, dim, NUM_PAGES, NUM_LAYERS)
                tl.store(cache + kv_offset, k)
                tl.store(cache + kv_offset + VALUE_STRIDE, v)

            updated = ()
            for i in tl.static_range(Q_TILE):
                t = row_base + i // HEADS_PER_CTA
                score = _gqa_score(queries[i], k.to(tl.float32)[None, :], (warp_row == 0) & (s <= t) & (t < ROWS))
                updated += (_online_update_step(states[i], score, v.to(tl.float32)[None, :]),)
            states = updated

    for start in tl.range(0, pos, BLOCK_N, num_stages=NUM_STAGES):
        page = _page_base(table, start // 256, layer_id, NUM_PAGES, NUM_LAYERS)
        for u in tl.static_range(KV_UNROLL):
            index = start + u * NUM_WARPS + warp_row
            valid = index < pos
            if CLAMPED_TILES:
                token = tl.minimum(index, pos - 1) % 256
                mask = True
            else:
                token = start % 256 + u * NUM_WARPS + warp_row
                mask = valid[:, None]
            key = cache + page + (token * 1024)[:, None] + (kv_head * 256 + dim)[None, :]
            k_tile = tl.load(key, mask, 0).to(tl.float32)
            if ISSUE_V_WITH_K:
                v_tile = tl.load(key + VALUE_STRIDE, mask, 0)
            scores = ()
            for i in tl.static_range(Q_TILE):
                scores += (_gqa_score(queries[i], k_tile, valid),)
            if not ISSUE_V_WITH_K:
                v_tile = tl.load(key + VALUE_STRIDE, mask, 0)
            updated = ()
            for i in tl.static_range(Q_TILE):
                updated += (_online_update_step(states[i], scores[i], v_tile.to(tl.float32)),)
            states = updated

    for i in tl.static_range(Q_TILE):
        t = row_base + i // HEADS_PER_CTA
        if t < ROWS:
            offset = (t * 24 + q_head_base + i % HEADS_PER_CTA) * 256
            _epilogue_store(states[i], gate + offset, out + offset, dim, ROUND_INTERMEDIATES)


@triton.jit
def flagmega_main_gqa_advance_seq(seq_lens, ROWS: tl.constexpr = 1):
    tl.store(seq_lens, tl.load(seq_lens) + ROWS)


def launch_decode_layer(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config=DEFAULT_CONFIG, q_workspace=None, query_start_loc=None,
):
    """Enqueue one layer on the active stream with the paged cache ABI.

    The cache is contiguous [page, layer, K/V, token, KV head, dimension].
    Q, gate, and output are contiguous [1, 24, 256]; current K/V are
    [1, 4, 256]. All activation storage uses the same dtype. The two-launch
    variant requires a Q-shaped workspace on the same device.
    """
    shape = (cache.shape[0], cache.shape[1])
    options = {
        "BLOCK_N": config.block_n,
        "NUM_WARPS": config.num_warps,
        "NUM_STAGES": config.num_stages,
        "ISSUE_V_WITH_K": config.issue_v_with_k,
        "CLAMPED_TILES": config.clamped_tiles,
        "ROUND_INTERMEDIATES": round_intermediates,
        "num_warps": config.num_warps,
        "num_stages": config.num_stages,
        "maxnreg": config.maxnreg,
    }
    if config.variant == "1launch":
        kernels = (flagmega_main_gqa_decode_attn_fused[(24,)](
            q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens,
            slot_mapping, table, out, layer_id, *shape, query_start_loc=query_start_loc, **options,
        ),)
    elif config.variant == "2launch" and q_workspace is not None:
        prep = flagmega_main_gqa_qk_norm_rope_kv_cache[(28,)](
            q, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
            table, q_workspace, layer_id, *shape, round_intermediates, num_warps=1,
        )
        attn = flagmega_main_gqa_paged_attn_gated[(24,)](
            q_workspace, gate, cache, seq_lens, table, out, layer_id, *shape, **options,
        )
        kernels = (prep, attn)
    else:
        raise ValueError("expected 1launch or 2launch with a Q workspace")
    if advance_sequence:
        kernels += (flagmega_main_gqa_advance_seq[(1,)](seq_lens, num_warps=1),)
    return kernels


def launch_decode_layer_m(
    q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping,
    table, out, layer_id, *, round_intermediates=True, advance_sequence=False,
    config: MultiRowDecodeConfig | None = None, query_start_loc=None,
):
    """Enqueue one multi-row layer using the same paged-cache ABI as decode-1."""
    rows = q.shape[0]
    if not 2 <= rows <= 6:
        raise ValueError("multi-row GQA requires two to six rows")
    if config is None:
        config = MULTIROW_DEFAULT_CONFIGS[rows]
    grid = (24 // config.heads_per_cta, triton.cdiv(rows, config.rows_per_cta))
    kernel = flagmega_main_gqa_decode_attn_fused_m[grid](
        q, gate, k, v, q_weight, k_weight, cosine, sine, cache, seq_lens, slot_mapping, table, out,
        layer_id, *cache.shape[:2], rows, config.heads_per_cta, config.rows_per_cta, config.num_warps,
        config.kv_unroll, config.num_stages, config.issue_v_with_k, config.q_in_bf16,
        config.clamped_tiles, round_intermediates, query_start_loc,
        num_warps=config.num_warps, num_stages=config.num_stages, maxnreg=config.maxnreg,
    )
    if advance_sequence:
        return kernel, flagmega_main_gqa_advance_seq[(1,)](seq_lens, rows, num_warps=1)
    return (kernel,)
