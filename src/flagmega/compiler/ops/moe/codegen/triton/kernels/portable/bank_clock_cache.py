# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton JIT helpers for dynamic CLOCK tiered-bank resolution and staging."""

import triton
import triton.language as tl


@triton.jit
def clock_bank_resolve(
    offsets_base,
    indices_ptr,
    layer_desc_base,
    resolved_ptr,
    miss_ptr,
    tokens,
    LAYER_ID,
    NUM_LAYERS: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ROUTES: tl.constexpr,
    IDX_TOK_STRIDE: tl.constexpr,
    IDX_ROUTE_STRIDE: tl.constexpr,
    RES_TOK_STRIDE: tl.constexpr,
    RES_ROUTE_STRIDE: tl.constexpr,
    MISS_TOK_STRIDE: tl.constexpr,
    MISS_ROUTE_STRIDE: tl.constexpr,
):
    res_begin = tl.load(layer_desc_base + LAYER_ID * 18 + 2)
    cold_begin = tl.load(layer_desc_base + LAYER_ID * 18 + 4)
    cache_stride: tl.constexpr = 10 + 256 + ROUTES
    cache_row = offsets_base + (2 * NUM_LAYERS * NUM_EXPERTS + 1) + LAYER_ID * cache_stride
    slot_count = tl.load(cache_row + 0).to(tl.int32)
    if slot_count <= 0:
        for tok in tl.range(0, tokens):
            for route in tl.static_range(ROUTES):
                expert = tl.load(indices_ptr + tok * IDX_TOK_STRIDE + route * IDX_ROUTE_STRIDE).to(tl.int64)
                entry = (LAYER_ID * NUM_EXPERTS + expert) * 2
                res_off = tl.load(offsets_base + entry)
                cold_off = tl.load(offsets_base + entry + 1)
                is_cold = res_off < 0
                abs_cold = cold_begin + cold_off
                tl.store(
                    resolved_ptr + tok * RES_TOK_STRIDE + route * RES_ROUTE_STRIDE,
                    tl.where(is_cold, ~abs_cold, res_begin + res_off),
                )
                tl.store(
                    miss_ptr + tok * MISS_TOK_STRIDE + route * MISS_ROUTE_STRIDE,
                    tl.where(is_cold, abs_cold, -1),
                )
        return

    hand = tl.load(cache_row + 2).to(tl.int32)
    hits = tl.load(cache_row + 3)
    misses = tl.load(cache_row + 4)
    s_idx = tl.arange(0, 256)
    s_valid = s_idx < slot_count
    owners = tl.load(cache_row + 10 + s_idx, mask=s_valid, other=-1)
    w_idx = s_idx // 64
    b_idx = (s_idx % 64).to(tl.int64)
    ref_words = tl.load(cache_row + 6 + w_idx, mask=s_valid, other=0)
    ref_mask = ((ref_words >> b_idx) & 1) != 0
    pin_mask = tl.zeros((256,), tl.int1)
    staged_mask = tl.zeros((256,), tl.int1)
    cold_flag: tl.constexpr = 1 << 62
    for tok in tl.range(0, tokens):
        for route in tl.static_range(ROUTES):
            expert = tl.load(indices_ptr + tok * IDX_TOK_STRIDE + route * IDX_ROUTE_STRIDE).to(tl.int64)
            hit_slot = s_valid & (owners == expert)
            pin_mask = pin_mask | hit_slot
            ref_mask = ref_mask | hit_slot
    for tok in tl.range(0, tokens):
        for route in tl.static_range(ROUTES):
            expert = tl.load(indices_ptr + tok * IDX_TOK_STRIDE + route * IDX_ROUTE_STRIDE).to(tl.int64)
            entry = (LAYER_ID * NUM_EXPERTS + expert) * 2
            res_off = tl.load(offsets_base + entry)
            res_out = resolved_ptr + tok * RES_TOK_STRIDE + route * RES_ROUTE_STRIDE
            miss_out = miss_ptr + tok * MISS_TOK_STRIDE + route * MISS_ROUTE_STRIDE
            if res_off >= 0:
                hits += 1
                is_staged = tl.sum((s_valid & (owners == expert) & staged_mask).to(tl.int32), 0) != 0
                tl.store(res_out, tl.where(is_staged, (res_begin + res_off) | cold_flag, res_begin + res_off))
                tl.store(miss_out, -1)
            else:
                cold_off = tl.load(offsets_base + entry + 1)
                abs_cold = cold_begin + cold_off
                dist = (s_idx - hand + slot_count) % slot_count
                unpinned = s_valid & (~pin_mask)
                prio = tl.where(
                    unpinned & (~ref_mask),
                    dist,
                    tl.where(unpinned, dist + slot_count, 1000000),
                )
                best_prio = tl.min(prio, axis=0)
                if best_prio < 1000000:
                    victim = (hand + best_prio) % slot_count
                    clear = tl.where(best_prio < slot_count, unpinned & (dist < best_prio), unpinned)
                    ref_mask = ref_mask & (~clear)
                    v_mask = s_idx == victim
                    pin_mask = pin_mask | v_mask
                    ref_mask = ref_mask | v_mask
                    staged_mask = staged_mask | v_mask
                    hand = (victim + 1) % slot_count
                    old_exp = tl.load(cache_row + 10 + victim)
                    old_entry = (LAYER_ID * NUM_EXPERTS + old_exp) * 2
                    new_res = tl.load(offsets_base + old_entry)
                    tl.store(offsets_base + old_entry, -1)
                    tl.store(offsets_base + entry, new_res)
                    tl.store(cache_row + 10 + victim, expert)
                    tl.debug_barrier()
                    owners = tl.where(v_mask, expert, owners)
                    misses += 1
                    tl.store(res_out, (res_begin + new_res) | cold_flag)
                    tl.store(miss_out, abs_cold)
                else:
                    misses += 1
                    tl.store(res_out, ~abs_cold)
                    tl.store(miss_out, tl.where(tok == 0, abs_cold, -1))
    tl.store(cache_row + 2, hand.to(tl.int64))
    tl.store(cache_row + 3, hits)
    tl.store(cache_row + 4, misses)
    u_bit = tl.full((256,), 1, tl.uint64) << b_idx.to(tl.uint64)
    bits = tl.where(ref_mask & s_valid, u_bit.to(tl.int64, bitcast=True), tl.full((256,), 0, tl.int64))
    words = tl.sum(tl.reshape(bits, (4, 64)), axis=1)
    tl.store(cache_row + 6 + tl.arange(0, 4), words)


@triton.jit
def stage_bank_slot(
    cold_base,
    dst_base,
    miss_off,
    chunk,
    SLOT_BYTES: tl.constexpr,
    STAGE_CHUNKS: tl.constexpr,
    STAGE_VEC_BYTES: tl.constexpr,
):
    if SLOT_BYTES % 4 == 0 and STAGE_VEC_BYTES >= 4:
        total_words: tl.constexpr = SLOT_BYTES // 4
        chunk_words: tl.constexpr = (total_words + STAGE_CHUNKS - 1) // STAGE_CHUNKS
        start_w = chunk * chunk_words
        end_w = tl.minimum(start_w + chunk_words, total_words)
        src_w = (cold_base + miss_off).to(tl.pointer_type(tl.uint32))
        dst_w = dst_base.to(tl.pointer_type(tl.uint32))
        copy = tl.arange(0, STAGE_VEC_BYTES // 4)
        for off in tl.range(start_w, end_w, STAGE_VEC_BYTES // 4):
            idx = off + copy
            mask = idx < end_w
            tl.store(dst_w + idx, tl.load(src_w + idx, mask, other=0), mask)
    else:
        chunk_bytes: tl.constexpr = (SLOT_BYTES + STAGE_CHUNKS - 1) // STAGE_CHUNKS
        start_b = chunk * chunk_bytes
        end_b = tl.minimum(start_b + chunk_bytes, SLOT_BYTES)
        copy = tl.arange(0, 128)
        for off in tl.range(start_b, end_b, 128):
            idx = off + copy
            mask = idx < end_b
            tl.store(dst_base + idx, tl.load(cold_base + miss_off + idx, mask, other=0), mask)


@triton.jit
def stage_bank_flat(
    cold_base,
    resident_base,
    stage_base,
    miss_ptr,
    slots_ptr,
    tokens,
    ROUTES: tl.constexpr,
    SLOT_BYTES: tl.constexpr,
    STAGE_VEC_BYTES: tl.constexpr,
    MISS_TOK_STRIDE: tl.constexpr,
    MISS_ROUTE_STRIDE: tl.constexpr,
    SLOT_TOK_STRIDE: tl.constexpr,
    SLOT_ROUTE_STRIDE: tl.constexpr,
):
    """Flat multi-CTA cold expert copier with single-load early exit on zero misses."""
    total_pairs = tokens * ROUTES
    lane = tl.arange(0, 128)
    live = lane < total_pairs
    tok_l = lane // ROUTES
    route_l = lane % ROUTES
    miss_v = tl.load(miss_ptr + tok_l * MISS_TOK_STRIDE + route_l * MISS_ROUTE_STRIDE, live, -1).to(tl.int64)
    is_miss = live & (miss_v >= 0)
    if tl.sum(is_miss.to(tl.int32), 0) == 0:
        return
    slot_mask: tl.constexpr = (1 << 62) - 1
    pid = tl.program_id(0)
    n_ctas = tl.num_programs(0)
    total_words: tl.constexpr = SLOT_BYTES // 4
    vec_w: tl.constexpr = STAGE_VEC_BYTES // 4
    copy = tl.arange(0, vec_w)
    for tok in tl.range(0, tokens):
        for route in tl.static_range(ROUTES):
            m_off = tl.load(miss_ptr + tok * MISS_TOK_STRIDE + route * MISS_ROUTE_STRIDE).to(tl.int64)
            if m_off >= 0:
                s_val = tl.load(slots_ptr + tok * SLOT_TOK_STRIDE + route * SLOT_ROUTE_STRIDE).to(tl.int64)
                resident = s_val >= 0
                if resident | (tok == 0):
                    # Keep the two memory bases separate for AMD buffer lowering.
                    clean_slot = tl.where(resident, s_val & slot_mask, 0)
                    dst_resident = (resident_base + clean_slot).to(tl.pointer_type(tl.uint32))
                    dst_stage = (stage_base + route * SLOT_BYTES).to(tl.pointer_type(tl.uint32))
                    chunk_w = (total_words + n_ctas - 1) // n_ctas
                    start_w = pid * chunk_w
                    end_w = tl.minimum(start_w + chunk_w, total_words)
                    src_w = (cold_base + m_off).to(tl.pointer_type(tl.uint32))
                    for off in tl.range(start_w, end_w, vec_w):
                        idx = off + copy
                        mask = idx < end_w
                        val = tl.load(src_w + idx, mask, other=0, eviction_policy="evict_first")
                        tl.store(dst_resident + idx, val, mask & resident, eviction_policy="evict_first")
                        tl.store(dst_stage + idx, val, mask & ~resident, eviction_policy="evict_first")
