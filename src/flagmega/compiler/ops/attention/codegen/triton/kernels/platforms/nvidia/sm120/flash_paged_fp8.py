# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 causal paged GQA using e4m3 tensor-core products and FP32 PV accumulation."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import num_warps

from .flash_paged_int8 import _page_offset, _reciprocal, _row_number


@triton.jit
def _fp8_operand_scratch(BN: tl.constexpr, PARTS: tl.constexpr = 4):
    layout: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    tiles = ()
    for _ in tl.static_range(PARTS):
        tiles += (gpu.alloc((BN, 64), tl.uint8, layout=layout),)
    return tiles


@triton.jit
def _prefill_fp8_query(
    q_ptr, first, kv_head, tokens, ST: tl.constexpr, SH: tl.constexpr, STRIDE: tl.constexpr,
    G: tl.constexpr, SCALE: tl.constexpr, BM: tl.constexpr, MMA: tl.constexpr, REGISTER_PARTS: tl.constexpr,
):
    # Match the MMA A operand lane coordinates before the conversion. Each
    # lane owns rows r and r+8 in its 16-row instruction tile.
    layout: tl.constexpr = gpu.BlockEncoding([2, 2], [8, 4], [4, 1], [1, 0])
    row = gpu.set_layout(tl.arange(0, BM), gpu.SlicedEncoding(1, layout))
    logical = (row // 16) * 16 + (row % 2) * 8 + (row % 16) // 2
    token = first + logical // G
    base = q_ptr + token * ST + (kv_head * G + logical % G) * SH
    active = token < tokens
    col = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, layout))
    peak = gpu.set_layout(tl.full((BM,), 0.0, tl.float32), gpu.SlicedEncoding(1, layout))
    raw = ()
    for part in tl.static_range(4):
        q = tl.load(base[:, None] + (col[None, :] + part * 64) * STRIDE, active[:, None], 0).to(tl.float32)
        raw += (q,)
        peak = tl.maximum(peak, tl.max(tl.abs(q), 1))
    scale = tl.maximum(peak / 15.0, 1e-12)
    inv = _reciprocal(scale)
    tail = _fp8_operand_scratch(BM, 4 - REGISTER_PARTS)
    tiles = ()
    for part in tl.static_range(4):
        code = tl.clamp(raw[part] * inv[:, None], -15.0, 15.0).to(tl.float8e4nv)
        tile = code.reshape(BM // 16, 8, 2, 64).permute(0, 2, 1, 3).reshape(BM, 64)
        if part >= REGISTER_PARTS:
            tail[part - REGISTER_PARTS].store(tile.to(tl.uint8, bitcast=True))
            tiles += (tail[part - REGISTER_PARTS],)
        else:
            tiles += (gpu.set_layout(tile, gpu.DotOperandEncoding(0, MMA, 4)),)
    tl.debug_barrier()
    scale = scale.reshape(BM // 16, 8, 2).permute(0, 2, 1).reshape(BM)
    return tiles, gpu.set_layout(scale * SCALE, gpu.SlicedEncoding(1, MMA))


@triton.jit
def _copy_tile_part(base, row, valid, dst, PART: tl.constexpr, BN: tl.constexpr, CACHE: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 16], [8, 4], [num_warps(), 1], [1, 0])
    col = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, layout))
    row = gpu.set_layout(row, gpu.SlicedEncoding(1, layout))
    ptr = base + row[:, None] * 256 + PART * 64 + col[None, :]
    if valid is None:
        gpu.copy(ptr, dst, [BN, 64], is_async=True, cache_modifier=CACHE)
    else:
        mask = gpu.set_layout(valid, gpu.SlicedEncoding(1, layout))
        gpu.copy(ptr, dst, [BN, 64], mask=mask[:, None], is_async=True, cache_modifier=CACHE)


@triton.jit
def _copy_fp8_tile(base, row, valid, scratch, BN: tl.constexpr, CACHE: tl.constexpr):
    for part in tl.static_range(4):
        _copy_tile_part(base, row, valid, scratch[part], part, BN, CACHE)
    gpu.async_commit_group()


@triton.jit
def _fp8_accumulators(BM: tl.constexpr, MMA: tl.constexpr, FP32_PV: tl.constexpr = False):
    row: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    m = gpu.set_layout(tl.full((BM,), -float("inf"), tl.float32), row)
    denom = gpu.set_layout(tl.zeros((BM,), tl.float32), row)
    norm = gpu.set_layout(tl.full((BM,), 1.0, tl.float32), row)
    dtype: tl.constexpr = tl.float32 if FP32_PV else tl.float16
    zero = gpu.set_layout(tl.zeros((BM, 64), dtype), MMA)
    return m, denom, norm, (zero, zero, zero, zero)


@triton.jit
def _flash_fp8_segment(
    cache, pages, layer, kv_head, start, end, q_prefix, last, q, q_scale,
    m, denom, norm, running_peak, acc, keys, values, p_smem,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr, LAYERS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, STEP: tl.constexpr, MMA: tl.constexpr,
    CACHE: tl.constexpr, IS_PREFILL: tl.constexpr, MASKED: tl.constexpr, schedule=None,
    ancestors=None, tree_base=0, tree=False, FP32_PV: tl.constexpr = False,
    scheduled_masks=None, scheduled_ranks=None, tokens_in_tile=None,
):
    plane_size: tl.constexpr = STORAGE_ROWS * KV_HEADS * 256
    scale_offset: tl.constexpr = PAGE_SIZE * KV_HEADS * 256
    col_layout: tl.constexpr = gpu.SlicedEncoding(0, MMA)
    a0, a1, a2, a3 = acc
    col = gpu.set_layout(tl.arange(0, BN), col_layout)
    pv_dtype: tl.constexpr = a0.dtype
    dot_dtype: tl.constexpr = tl.float32 if FP32_PV else tl.float16
    tiles_per_page: tl.constexpr = PAGE_SIZE // BN
    packed: tl.constexpr = scheduled_masks is not None
    index = start
    if packed:
        rank = start // tiles_per_page
        index = _fp8_next_rank_page(scheduled_masks, scheduled_ranks, index % tiles_per_page, end, rank, tiles_per_page)
    if index < end:
        start_tile = _scheduled_fp8_tile(schedule, index, tiles_per_page, False)
        key = cache + _page_offset(pages, start_tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
        row = _row_number(start_tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        valid = start_tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_fp8_tile(key, row, valid, keys, BN, CACHE)
    while index < end:
        tile = _scheduled_fp8_tile(schedule, index, tiles_per_page, False)
        key = cache + _page_offset(pages, tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
        value = key + plane_size
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        scale_row = gpu.set_layout(row, col_layout)
        valid = tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_fp8_tile(value, row, valid, values, BN, CACHE)
        k_sc = tl.load((key + scale_offset).to(tl.pointer_type(tl.float16)) + scale_row).to(tl.float32)
        gpu.async_wait_group(1)
        tl.debug_barrier()
        scores = gpu.set_layout(tl.zeros((BM, BN), tl.float16), MMA)
        for part in tl.static_range(4):
            k = tl.trans(keys[part].load().to(tl.float8e4nv, bitcast=True))
            scores = tl.dot(q[part], k, scores, out_dtype=tl.float16)

        scores_f32 = scores.to(tl.float32) * (q_scale[:, None] * k_sc[None, :])
        v_scale_ptr = (value + scale_offset).to(tl.pointer_type(tl.float16)) + scale_row
        if MASKED:
            v_column_scale = tl.load(v_scale_ptr, tile * BN + col < last, 0.0).to(tl.float32)
            column = tile * BN + col[None, :]
            visible = column < q_prefix[:, None]
            if packed:
                page = index // tiles_per_page
                mask = tl.load(scheduled_masks + page).to(tl.int32)
                ranks = tl.load(scheduled_ranks + page).to(tl.int32)
                select = ((mask >> tokens_in_tile) & 1) != 0
                select &= ((ranks >> (2 * tokens_in_tile)) & 3) == rank
                visible &= select[:, None]
            if ancestors is not None and tree:
                slot = column - tree_base
                allowed = ((ancestors[:, None] >> tl.maximum(slot, 0)) & 1) != 0
                visible &= (slot < 0) | allowed
            scores_f32 = tl.where(visible, scores_f32, -float("inf"))
            v_peak = tl.max(tl.where(visible, v_column_scale[None, :], 0.0), 1)
        else:
            v_column_scale = tl.load(v_scale_ptr).to(tl.float32)
            v_peak = tl.max(v_column_scale, 0) + tl.zeros_like(q_scale)

        # Reuse the key buffer after every warp has consumed it.
        tl.debug_barrier()
        next_index = index + STEP
        if packed:
            next_index = _fp8_next_rank_page(
                scheduled_masks, scheduled_ranks, index + tiles_per_page, end, rank, tiles_per_page,
            )
        if next_index < end:
            next_tile = _scheduled_fp8_tile(schedule, next_index, tiles_per_page, False)
            next_key = cache + _page_offset(pages, next_tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
            next_row = _row_number(next_tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
            next_valid = next_tile * BN + tl.arange(0, BN) < last if MASKED else None
            _copy_fp8_tile(next_key, next_row, next_valid, keys, BN, CACHE)
            gpu.async_wait_group(1)
        else:
            gpu.async_wait_group(0)

        tile_m = tl.max(scores_f32, 1)
        next_m = tl.maximum(m, tile_m)
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.where(next_m == -float("inf"), 1.0, tl.math.exp2(m - safe_m))
        diff = scores_f32 - safe_m[:, None]
        if IS_PREFILL:
            p = tl.inline_asm_elementwise(
                "ex2.approx.f16x2 $0, $1;", constraints="=r,r", args=[diff.to(tl.float16)],
                dtype=tl.float16, is_pure=True, pack=2,
            )
        else:
            p = tl.math.exp2(diff)
        denom = denom * alpha + tl.sum(p.to(tl.float32), 1)

        # Bound the FP16 numerator for long prefixes. Decode uses only the
        # visible value scales so batching more queries keeps each row invariant.
        running_peak = tl.maximum(running_peak, v_peak)
        next_norm = tl.maximum(running_peak, 1e-12) * tl.maximum(1.0, denom / 32.0)
        next_norm = tl.where(denom > 0, tl.maximum(next_norm, 1e-12), norm)
        inv_norm = _reciprocal(next_norm)
        p_scaled = (p * v_column_scale[None, :] * (64.0 * inv_norm)[:, None]).to(tl.float16)
        p_smem.store(tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f16x2 $0, $1;", constraints="=h,r",
            args=[p_scaled], dtype=tl.float8e4nv, is_pure=True, pack=2,
        ))
        prev = (alpha * norm * inv_norm).to(pv_dtype)
        if FP32_PV and MASKED:
            # An extra fully masked tile in the packed launch is a no-op
            # for this row, even when norm * inv_norm rounds away from one.
            prev = tl.where(tile_m == -float("inf"), 1.0, prev)
        prev = prev[:, None]
        tl.debug_barrier()
        p_in = p_smem.load()
        a0 = tl.dot(p_in, values[0].load().to(tl.float8e4nv, bitcast=True),
                    (a0 * prev).to(dot_dtype), out_dtype=dot_dtype).to(pv_dtype)
        a1 = tl.dot(p_in, values[1].load().to(tl.float8e4nv, bitcast=True),
                    (a1 * prev).to(dot_dtype), out_dtype=dot_dtype).to(pv_dtype)
        a2 = tl.dot(p_in, values[2].load().to(tl.float8e4nv, bitcast=True),
                    (a2 * prev).to(dot_dtype), out_dtype=dot_dtype).to(pv_dtype)
        a3 = tl.dot(p_in, values[3].load().to(tl.float8e4nv, bitcast=True),
                    (a3 * prev).to(dot_dtype), out_dtype=dot_dtype).to(pv_dtype)
        tl.debug_barrier()
        m = next_m
        norm = next_norm
        index = next_index
    return m, denom, norm, running_peak, (a0, a1, a2, a3)


@triton.jit
def _fp8_next_rank_page(masks, ranks, index, end, rank, TILES_PER_PAGE: tl.constexpr):
    # Spread eight token bits into the low bits of eight pairs. Compare
    # each 2-bit schedule rank against this CTA's rank in parallel.
    rank_bits = rank * 0x5555
    found = False
    while index < end and not found:
        page = index // TILES_PER_PAGE
        mask = tl.load(masks + page).to(tl.int32)
        mask = (mask | (mask << 4)) & 0x0F0F
        mask = (mask | (mask << 2)) & 0x3333
        mask = (mask | (mask << 1)) & 0x5555
        diff = tl.load(ranks + page).to(tl.int32) ^ rank_bits
        found = (mask & ~(diff | (diff >> 1))) != 0
        index += tl.where(found, 0, TILES_PER_PAGE)
    return index


@triton.jit
def _scheduled_fp8_tile(schedule, index, TILES_PER_PAGE: tl.constexpr, IN_SHARED: tl.constexpr = True):
    if schedule is None:
        tile = index
    else:
        if IN_SHARED:
            page = tl.load(gpu.local_ptr(schedule, (index // TILES_PER_PAGE,)))
        else:
            page = tl.load(schedule + index // TILES_PER_PAGE)
        tile = page * TILES_PER_PAGE + index % TILES_PER_PAGE
    return tile


@triton.jit
def _fp8_prefill_segment(
    cache, pages, layer, kv_head, start, end, prefix, last, query, q_scale, m, denom, norm, acc, keys, values, p_smem,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr, LAYERS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr, STAGES: tl.constexpr, MASKED: tl.constexpr,
    REGISTER_PARTS: tl.constexpr, schedule=None,
):
    plane_size: tl.constexpr = STORAGE_ROWS * KV_HEADS * 256
    scale_offset: tl.constexpr = PAGE_SIZE * KV_HEADS * 256
    col_layout: tl.constexpr = gpu.SlicedEncoding(0, MMA)
    q_dot: tl.constexpr = gpu.DotOperandEncoding(0, MMA, 4)
    v_dot: tl.constexpr = gpu.DotOperandEncoding(1, MMA, 4)
    col = gpu.set_layout(tl.arange(0, BN), col_layout)
    if start < end:
        tile = _scheduled_fp8_tile(schedule, start, PAGE_SIZE // BN)
        key = cache + _page_offset(pages, tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        live = tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_fp8_tile(key, row, live, keys, BN, ".ca")
    for i in tl.range(start, end, num_stages=STAGES):
        tile = _scheduled_fp8_tile(schedule, i, PAGE_SIZE // BN)
        key = cache + _page_offset(pages, tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
        value = key + plane_size
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        scale_row = gpu.set_layout(row, col_layout)
        live = tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_fp8_tile(value, row, live, values, BN, ".ca")
        k_ptr = (key + scale_offset).to(tl.pointer_type(tl.float16)) + scale_row
        k_scale = tl.load(k_ptr).to(tl.float32)
        gpu.async_wait_group(1)
        tl.debug_barrier()
        scores = gpu.set_layout(tl.zeros((BM, BN), tl.float16), MMA)
        for part in tl.static_range(4):
            k = tl.trans(keys[part].load().to(tl.float8e4nv, bitcast=True))
            if part >= REGISTER_PARTS:
                q = gpu.set_layout(query[part].load().to(tl.float8e4nv, bitcast=True), q_dot)
            else:
                q = query[part]
            scores = tl.dot(q, k, scores, out_dtype=tl.float16)
        tl.debug_barrier()
        if i + 1 < end:
            next_tile = _scheduled_fp8_tile(schedule, i + 1, PAGE_SIZE // BN)
            next_key = cache + _page_offset(pages, next_tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
            next_row = _row_number(next_tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
            next_live = next_tile * BN + tl.arange(0, BN) < last if MASKED else None
            _copy_fp8_tile(next_key, next_row, next_live, keys, BN, ".ca")
        v_ptr = (value + scale_offset).to(tl.pointer_type(tl.float16)) + scale_row
        if MASKED:
            v_scale = tl.load(v_ptr, tile * BN + col < last, 0).to(tl.float32)
            visible = tile * BN + col[None, :] < prefix[:, None]
            v_peak = tl.max(tl.where(visible, v_scale[None, :], 0.0), 1)
        else:
            v_scale = tl.load(v_ptr).to(tl.float32)
            v_peak = tl.max(v_scale, 0) + tl.zeros_like(q_scale)
        logits = scores.to(tl.float32) * (q_scale[:, None] * k_scale[None, :])
        if MASKED:
            logits = tl.where(visible, logits, -float("inf"))
        next_m = tl.maximum(m, tl.max(logits, 1))
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m) if MASKED else next_m
        p = tl.inline_asm_elementwise(
            "ex2.approx.f16x2 $0, $1;", constraints="=r,r", args=[(logits - safe_m[:, None]).to(tl.float16)],
            dtype=tl.float16, is_pure=True, pack=2,
        )
        alpha = tl.exp2(m - safe_m)
        if MASKED:
            alpha = tl.where(next_m == -float("inf"), 1.0, alpha)
        denom = denom * alpha + tl.sum(p.to(tl.float32), 1)
        next_norm = tl.maximum(norm, v_peak / 64.0)
        inv_norm = _reciprocal(next_norm)
        p_scale = v_scale[None, :] * inv_norm[:, None]
        if MASKED:
            p_scale = tl.where(visible, p_scale, 0.0)
        p_smem.store(tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f16x2 $0, $1;", constraints="=h,r",
            args=[p * p_scale.to(tl.float16)], dtype=tl.float8e4nv, is_pure=True, pack=2,
        ))
        prev = alpha * norm * inv_norm
        if i + 1 < end:
            gpu.async_wait_group(1)
        else:
            gpu.async_wait_group(0)
        tl.debug_barrier()
        p_in = gpu.set_layout(p_smem.load(), q_dot)
        updated = ()
        for part in tl.static_range(4):
            v = gpu.set_layout(values[part].load().to(tl.float8e4nv, bitcast=True), v_dot)
            prior = acc[part] * prev[:, None]
            updated += (tl.dot(p_in, v, prior, out_dtype=tl.float32),)
        tl.debug_barrier()
        m = next_m
        norm = next_norm
        acc = updated
    return m, denom, norm, acc


@triton.jit
def _sparse_page_list(top, last, PAGE_SIZE: tl.constexpr, TOP_PAGES: tl.constexpr, MAX_PAGES: tl.constexpr):
    KEEP: tl.constexpr = triton.next_power_of_2(TOP_PAGES - 10)
    LIST: tl.constexpr = triton.next_power_of_2(TOP_PAGES)
    chosen = MAX_PAGES - (top & 0xFFFF).to(tl.int32)
    chosen = tl.sort(tl.where(tl.arange(0, KEEP) < TOP_PAGES - 10, chosen, MAX_PAGES), descending=False)
    i = tl.arange(0, LIST)
    middle = tl.gather(chosen, tl.minimum(tl.maximum(i - 2, 0), KEEP - 1), 0)
    return tl.where(i < 2, i, tl.where(i < TOP_PAGES - 8, middle, tl.cdiv(last, PAGE_SIZE) + i - TOP_PAGES))


@triton.jit
def _fp8_sparse_pages(
    query, cache, pages, layer, kv_head, last, STRIDE_H: tl.constexpr, STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, TOP_PAGES: tl.constexpr, MAX_PAGES: tl.constexpr,
):
    PROBE_TILE: tl.constexpr = 128
    KEEP: tl.constexpr = triton.next_power_of_2(TOP_PAGES - 10)
    local_start = tl.cdiv(last, PAGE_SIZE) - 8
    dim = tl.arange(0, 4) * 65
    if G == 1:
        q = tl.load(query + dim * STRIDE_D).to(tl.float32)
    else:
        heads = tl.arange(0, G)
        q = tl.load(query + heads[:, None] * STRIDE_H + dim[None, :] * STRIDE_D).to(tl.float32)
        q = tl.sum(q, 0) * (1.0 / G)
    top = tl.full((KEEP,), 0, tl.uint32)
    for begin in tl.range(2, local_start, PROBE_TILE, num_stages=1):
        offset = begin + tl.arange(0, PROBE_TILE)
        viable = offset < local_start
        physical = tl.load(pages + offset, viable, 0).to(tl.int64)
        plane = cache + (physical * LAYERS + layer) * (2 * STORAGE_ROWS * KV_HEADS * 256)
        probe = tl.full((PROBE_TILE,), 0.0, tl.float32)
        for sample in tl.static_range(2):
            row = ((PAGE_SIZE // 4) * (1 + 2 * sample)) * KV_HEADS + kv_head
            k = tl.load(plane[:, None] + row * 256 + dim[None, :], viable[:, None], 0)
            scale = tl.load((plane + PAGE_SIZE * KV_HEADS * 256).to(tl.pointer_type(tl.float16)) + row, viable, 0)
            probe += tl.sum(k.to(tl.float8e4nv, bitcast=True).to(tl.float32) * q[None, :], 1) * scale.to(tl.float32)
        # Retain the upper 16 ordered score bits. For equal scores, prefer the earlier page.
        score = probe.to(tl.uint32, bitcast=True)
        ordered = tl.where((score >> 31) != 0, ~score, score ^ 0x80000000)
        key = (ordered & 0xFFFF0000) | (MAX_PAGES - offset).to(tl.uint32)
        candidates = tl.topk(tl.where(viable, key, 0), KEEP)
        top = tl.topk(tl.cat(top, candidates, can_reorder=True), KEEP)
    return _sparse_page_list(top, last, PAGE_SIZE, TOP_PAGES, MAX_PAGES)


@triton.jit(do_not_specialize=["tokens"])
def flash_paged_fp8_sm120(
    q_ptr, cache, pages, slots, offsets, lengths, out, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr,
    gate_ptr=None, GATE_STRIDE_T: tl.constexpr = 0, GATE_STRIDE_H: tl.constexpr = 0,
    GATE_STRIDE_D: tl.constexpr = 1, SPARSE_TOP_PAGES: tl.constexpr = 0, MAX_PAGES: tl.constexpr = 1024,
):
    tl.static_assert(PAGE_SIZE % BN == 0 and BM % G == 0 and BN == 64)
    Q_STEP: tl.constexpr = BM // G
    tl.static_assert(BM == 64)
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [4, 1], [16, 8])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    total_tasks = tl.cdiv(tokens, Q_STEP) * KV_HEADS
    task = total_tasks - 1 - tl.program_id(0)
    if task < 0:
        return
    kv_head = task % KV_HEADS
    first = task // KV_HEADS * Q_STEP
    row = tl.arange(0, BM)
    token = first + row // G
    head = kv_head * G + row % G
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    # The epilogue reloads row coordinates so it does not use loop registers.
    output_rows = gpu.alloc((BM,), tl.int32)
    output_rows.store(token * (KV_HEADS * G) + head)
    prefix = gpu.set_layout(base + token + 1, row_layout)
    last = base + tl.minimum(first + Q_STEP, tokens)
    interior = (base + first + 1) // BN
    shared: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    schedule = None
    use_sparse = False
    if SPARSE_TOP_PAGES > 0:
        tl.static_assert(SPARSE_TOP_PAGES >= 11 and SPARSE_TOP_PAGES <= 128 and MAX_PAGES < 65536)
        schedule = gpu.alloc((triton.next_power_of_2(SPARSE_TOP_PAGES),), tl.int32)
        use_sparse = last > 32768
        if use_sparse:
            selected = _fp8_sparse_pages(
                q_ptr + first * Q_STRIDE_T + kv_head * G * Q_STRIDE_H, cache, pages, layer, kv_head, last,
                Q_STRIDE_H, Q_STRIDE_D, KV_HEADS, 1, PAGE_SIZE, STORAGE_ROWS, LAYERS, SPARSE_TOP_PAGES, MAX_PAGES,
            )
            schedule.store(selected)
            tl.debug_barrier()
    register_parts: tl.constexpr = 1 if SPARSE_TOP_PAGES > 0 else 2
    query, q_sc = _prefill_fp8_query(
        q_ptr, first, kv_head, tokens, Q_STRIDE_T, Q_STRIDE_H, Q_STRIDE_D, G, SCALE_LOG2, BM, MMA, register_parts,
    )
    keys = _fp8_operand_scratch(BN)
    values = _fp8_operand_scratch(BN)
    p_smem = gpu.alloc((BM, BN), tl.float8e4nv, layout=shared)
    m, l_sum, norm, acc = _fp8_accumulators(BM, MMA, True)
    norm *= 1e-20
    if SPARSE_TOP_PAGES > 0 and use_sparse:
        end = (SPARSE_TOP_PAGES - 1) * (PAGE_SIZE // BN) + tl.cdiv((last - 1) % PAGE_SIZE + 1, BN)
        _, l_sum, norm, acc = _fp8_prefill_segment(
            cache, pages, layer, kv_head, 0, end, prefix, last, query, q_sc, m, l_sum, norm, acc, keys, values, p_smem,
            KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, MMA, STAGES, True, register_parts, schedule,
        )
    else:
        m, l_sum, norm, acc = _fp8_prefill_segment(
            cache, pages, layer, kv_head, 0, interior, prefix, last, query, q_sc,
            m, l_sum, norm, acc, keys, values, p_smem,
            KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, MMA, STAGES, False, register_parts,
        )
        _, l_sum, norm, acc = _fp8_prefill_segment(
            cache, pages, layer, kv_head, interior, tl.cdiv(last, BN), prefix, last, query, q_sc,
            m, l_sum, norm, acc, keys, values, p_smem,
            KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, MMA, STAGES, True, register_parts,
        )
    inv_l = norm * _reciprocal(tl.where(l_sum > 0.0, l_sum, 1.0))
    output_row = gpu.set_layout(output_rows.load(), row_layout)
    token = output_row // (KV_HEADS * G)
    head = output_row % (KV_HEADS * G)
    valid = token < tokens
    out_base = gpu.set_layout(out + token * O_STRIDE_T + head * O_STRIDE_H, row_layout)
    valid = gpu.set_layout(valid, row_layout)
    col = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, MMA))
    for part in tl.static_range(4):
        result = acc[part] * inv_l[:, None]
        d = part * 64 + col[None, :]
        if gate_ptr is not None:
            base = gpu.set_layout(gate_ptr + token * GATE_STRIDE_T + head * GATE_STRIDE_H, row_layout)
            gate = tl.load(base[:, None] + d * GATE_STRIDE_D, valid[:, None], 0.0)
            result = _fp8_attention_gate(result, gate, out.dtype.element_ty)
        tl.store(out_base[:, None] + d * O_STRIDE_D, result, valid[:, None])


@triton.jit
def _fp8_attention_gate(value, gate, OUT_DTYPE: tl.constexpr):
    # Keep both store boundaries from attention * sigmoid(gate).
    weight = tl.sigmoid(gate.to(tl.float32)).to(gate.dtype).to(tl.float32)
    return value.to(OUT_DTYPE).to(tl.float32) * weight
