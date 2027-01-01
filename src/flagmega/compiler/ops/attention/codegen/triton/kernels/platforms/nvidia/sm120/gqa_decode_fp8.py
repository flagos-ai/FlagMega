# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Width-invariant packed GQA decode over FP8-e4m3 paged KV."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import num_warps

from .flash_paged_fp8 import (
    _flash_fp8_segment,
    _fp8_accumulators,
    _fp8_attention_gate,
    _fp8_operand_scratch,
    _fp8_sparse_pages,
)
from .flash_paged_int8 import _reciprocal
from .gqa_decode_int8 import _gqa_decode_packed_values, _store_packed_partial


@triton.jit
def _fp8_decode_base(slots, offsets, lengths, IS_RAGGED: tl.constexpr, TREE_VERIFY_ENABLED: tl.constexpr):
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    tree = False
    if TREE_VERIFY_ENABLED:
        tree = tl.load(lengths + 1) == 0x54524545
        if tree:
            base = tl.load(lengths)
    return base, tree


@triton.jit
def _fp8_tree_mask(lengths, token, live, tree, tree_parents_packed: tl.constexpr):
    if tree_parents_packed != 0:
        parents = tl.full((), tree_parents_packed, tl.uint64)
    else:
        lo = tl.load(lengths + 2).to(tl.uint32)
        hi = tl.load(lengths + 3).to(tl.uint32)
        parents = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
    node = tl.where(live & tree, token, 0).to(tl.int32)
    mask = 1 << node
    # Two parent links per iteration cover every legal path in a 16-slot tree.
    while tl.max(node, 0) != 0:
        parent = ((parents >> (4 * node)) & 15).to(tl.int32)
        node = ((parents >> (4 * parent)) & 15).to(tl.int32)
        mask |= (1 << parent) | (1 << node)
    return mask


@triton.jit
def _fp8_query(
    base, active, scratch, STRIDE: tl.constexpr, SCALE_LOG2: tl.constexpr, BM: tl.constexpr, MMA: tl.constexpr,
):
    load: tl.constexpr = gpu.BlockEncoding([1, 8], [1, 32], [num_warps(), 1], [1, 0])
    dot: tl.constexpr = gpu.DotOperandEncoding(0, MMA, 4)
    base = gpu.set_layout(base, gpu.SlicedEncoding(1, load))
    active = gpu.set_layout(active, gpu.SlicedEncoding(1, load))
    col = gpu.set_layout(tl.arange(0, 256), gpu.SlicedEncoding(0, load))
    q = tl.load(base[:, None] + col[None, :] * STRIDE, active[:, None], 0).to(tl.float32)
    peak = tl.max(tl.abs(q), 1)
    # With both inputs bounded by 15, the full QK product fits in FP16.
    scale = tl.maximum(peak / 15.0, 1e-12)
    code = tl.clamp(q * _reciprocal(scale)[:, None], -15.0, 15.0).to(tl.float8e4nv)
    grouped = code.reshape(BM, 4, 64).permute(0, 2, 1).reshape(BM, 64, 2, 2)
    even, odd = tl.split(grouped)
    q0, q2 = tl.split(even)
    q1, q3 = tl.split(odd)
    tiles = (q0, q1, q2, q3)
    dot_tiles = ()
    for i in tl.static_range(4):
        scratch[i].store(tiles[i].to(tl.uint8, bitcast=True))
        dot_tiles += (gpu.set_layout(scratch[i].load().to(tl.float8e4nv, bitcast=True), dot),)
    tl.debug_barrier()
    return dot_tiles, gpu.set_layout(scale * SCALE_LOG2, gpu.SlicedEncoding(1, MMA))


@triton.jit
def _fp8_tree_fp32_exact(
    cache, pages, layer, kv_head, split, total_tiles, prefix, last,
    q, q_sc, m, l_sum, norm, acc, scratch,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr, LAYERS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, SPLITS: tl.constexpr, MMA: tl.constexpr,
    ancestors, base, tree,
):
    # Use the same PV precision for every tile so a tile going from partial
    # to full as the serial path advances cannot change its rounding.
    layout: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    values = _fp8_operand_scratch(BN)
    probabilities = gpu.alloc((BM, BN), tl.float8e4nv, layout=layout)
    m, l_sum, norm, _, acc = _flash_fp8_segment(
        cache, pages, layer, kv_head, split, total_tiles, prefix, last, q, q_sc,
        m, l_sum, norm, norm * 0.0, acc, scratch, values, probabilities,
        KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, STAGES, SPLITS, MMA, ".cg", False, True,
        ancestors=ancestors, tree_base=base, tree=tree, FP32_PV=True,
    )
    scale = norm[:, None] * (1.0 / 64.0)
    return m, l_sum, (acc[0] * scale, acc[1] * scale, acc[2] * scale, acc[3] * scale)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_fp8_split_k(
    q_ptr, cache, pages, slots, offsets, lengths, partial_m, partial_l, partial_acc, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr, SPARSE_DECODE_TOP_PAGES: tl.constexpr = 0,
    TREE_VERIFY_ENABLED: tl.constexpr = False, tree_parents_packed: tl.constexpr = 0,
    selected_pages=None, union_pages=None, union_tok_mask=None, union_ranks=None, union_count=None,
):
    tl.static_assert(BM == 64 and BN == 64 and SPLITS > 0 and PAGE_SIZE % BN == 0 and BM % G == 0)
    Q_STEP: tl.constexpr = BM // G
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [4, num_warps() // 4], [16, 8])
    task = tl.program_id(0)
    if union_pages is not None:
        dense_tasks = tl.cdiv(tokens, Q_STEP) * KV_HEADS * SPLITS
        if task >= dense_tasks:
            gqa_decode_fp8_build_union_pages(
                slots, offsets, lengths, selected_pages, union_pages, union_tok_mask, union_ranks, union_count,
                tokens, KV_HEADS, IS_RAGGED, TREE_VERIFY_ENABLED, task_id=task - dense_tasks,
            )
            return
    kv_head = task % KV_HEADS
    split = task // KV_HEADS % SPLITS
    first = task // (KV_HEADS * SPLITS) * Q_STEP
    if first >= tokens:
        return
    base, tree = _fp8_decode_base(slots, offsets, lengths, IS_RAGGED, TREE_VERIFY_ENABLED)
    if SPARSE_DECODE_TOP_PAGES > 0 and base + first + 1 > 32768:
        return
    last = base + tl.minimum(first + Q_STEP, tokens)
    if SPARSE_DECODE_TOP_PAGES > 0:
        last = tl.minimum(last, 32768)
    total_tiles = tl.cdiv(last, BN)
    row = tl.arange(0, BM)
    token = first + row // G
    head = kv_head * G + row % G
    valid = token < tokens
    if SPARSE_DECODE_TOP_PAGES > 0:
        valid &= base + token + 1 <= 32768
    ml = ((split * tokens + token) * (KV_HEADS * G) + head).to(tl.int64)
    m, l_sum, norm, initial_acc = _fp8_accumulators(BM, MMA, num_warps() == 8)
    zero = gpu.set_layout(tl.zeros((BM, 64), tl.float32), MMA)
    acc = (zero, zero, zero, zero)
    if split < total_tiles:
        q_base = q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H
        scratch = _fp8_operand_scratch(BN)
        q, q_sc = _fp8_query(q_base, valid, scratch, Q_STRIDE_D, SCALE_LOG2, BM, MMA)
        row_layout: tl.constexpr = gpu.SlicedEncoding(1, MMA)
        prefix = gpu.set_layout(base + token + 1, row_layout)
        ancestors = None
        if TREE_VERIFY_ENABLED or tree_parents_packed != 0:
            tree = tree or tree_parents_packed != 0
            ancestors = tl.full((BM,), 0, tl.int32)
            if tree:
                ancestors = _fp8_tree_mask(lengths, token, valid, tree, tree_parents_packed)
            ancestors = gpu.set_layout(ancestors, row_layout)
        m, l_sum, acc = _fp8_tree_fp32_exact(
            cache, pages, layer, kv_head, split, total_tiles, prefix, last,
            q, q_sc, m, l_sum, norm, initial_acc, scratch, KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS,
            BM, BN, STAGES, SPLITS, MMA, ancestors, base, tree,
        )
    _store_packed_partial(partial_m, partial_l, partial_acc, ml, valid, m, l_sum, acc, MMA)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_fp8_select_pages(
    q_ptr, cache, pages, slots, offsets, lengths, selected_pages, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, IS_RAGGED: tl.constexpr,
    SPARSE_DECODE_TOP_PAGES: tl.constexpr, MAX_PAGES: tl.constexpr,
    TREE_VERIFY_ENABLED: tl.constexpr = False,
):
    task = tl.program_id(0)
    token = task // KV_HEADS
    if token >= tokens:
        return
    base, tree = _fp8_decode_base(slots, offsets, lengths, IS_RAGGED, TREE_VERIFY_ENABLED)
    last = base + token + 1
    if last <= 32768:
        return
    kv_head = task % KV_HEADS
    selected = _fp8_sparse_pages(
        q_ptr + token * Q_STRIDE_T + kv_head * G * Q_STRIDE_H, cache, pages, layer, kv_head, last,
        Q_STRIDE_H, Q_STRIDE_D, KV_HEADS, G, PAGE_SIZE, STORAGE_ROWS, LAYERS, SPARSE_DECODE_TOP_PAGES, MAX_PAGES,
    )
    i = tl.arange(0, triton.next_power_of_2(SPARSE_DECODE_TOP_PAGES))
    tl.store(selected_pages + task * SPARSE_DECODE_TOP_PAGES + i, selected, i < SPARSE_DECODE_TOP_PAGES)


@triton.jit
def _merge_union_page(left, left_mask, left_rank, right, right_mask, right_rank):
    same = left == right
    return right, right_mask | tl.where(same, left_mask, 0), right_rank | tl.where(same, left_rank, 0)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_fp8_build_union_pages(
    slots, offsets, lengths, selected_pages, union_pages, union_tok_mask, union_ranks, union_count, tokens,
    KV_HEADS: tl.constexpr, IS_RAGGED: tl.constexpr, TREE_VERIFY_ENABLED: tl.constexpr = False,
    task_id=None,
):
    PAGE_CAP: tl.constexpr = 256
    task = tl.program_id(0) if task_id is None else task_id
    kv_head = task % KV_HEADS
    first = task // KV_HEADS * 8
    base, _ = _fp8_decode_base(slots, offsets, lengths, IS_RAGGED, TREE_VERIFY_ENABLED)
    if first >= tokens or base + tl.minimum(first + 8, tokens) <= 32768:
        return
    idx = tl.arange(0, PAGE_CAP)
    token = first + idx // 32
    live = (token < tokens) & (base + token + 1 > 32768)
    page = tl.load(selected_pages + (token * KV_HEADS + kv_head) * 32 + idx % 32, live, 0)
    key = tl.sort(tl.where(live, (page << 8) | idx, 0x7FFFFFFF), descending=False)
    page = key >> 8
    token_bit = (key & 255) // 32
    rank = (key & 31) % 3
    _, token_mask, ranks = tl.associative_scan(
        (page, 1 << token_bit, rank << (2 * token_bit)), 0, _merge_union_page,
    )
    successor = tl.gather(page, tl.minimum(idx + 1, PAGE_CAP - 1), 0)
    unique = (key != 0x7FFFFFFF) & ((idx == PAGE_CAP - 1) | (page != successor))
    dst = tl.cumsum(unique.to(tl.int32), 0) - 1
    # Page IDs increase with logical position, so the final partial page
    # naturally comes after the other pages even when the group spans pages.
    tl.store(union_pages + task * PAGE_CAP + dst, page, unique)
    mask_ptr = union_tok_mask.to(tl.pointer_type(tl.uint16))
    rank_ptr = union_ranks.to(tl.pointer_type(tl.uint16))
    tl.store(mask_ptr + task * PAGE_CAP + dst, token_mask, unique)
    tl.store(rank_ptr + task * PAGE_CAP + dst, ranks, unique)
    tl.store(union_count + task, tl.sum(unique.to(tl.int32), 0))


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_fp8_sparse_split_k(
    q_ptr, cache, pages, slots, offsets, lengths, selected_pages, partial_m, partial_l, partial_acc, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    SPLITS: tl.constexpr, SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr, SPARSE_DECODE_TOP_PAGES: tl.constexpr,
    TREE_VERIFY_ENABLED: tl.constexpr = False, tree_parents_packed: tl.constexpr = 0,
    union_pages=None, union_tok_mask=None, union_ranks=None, union_count=None,
):
    tl.static_assert(BN == 64 and G == 8 and SPLITS == 12)
    expected_rows: tl.constexpr = 16 if union_pages is None else 64
    tl.static_assert(expected_rows == BM)
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [num_warps() // 4, 4], [16, 8])
    SHARED: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    TILE_PER_PAGE: tl.constexpr = PAGE_SIZE // BN
    task = tl.program_id(0)
    kv_head = task % KV_HEADS
    split = task // KV_HEADS % SPLITS
    group = task // (KV_HEADS * SPLITS)
    Q_STEP: tl.constexpr = 1 if union_pages is None else 8
    first = group * Q_STEP
    if first >= tokens:
        return
    base, tree = _fp8_decode_base(slots, offsets, lengths, IS_RAGGED, TREE_VERIFY_ENABLED)
    last = base + tl.minimum(first + Q_STEP, tokens)
    if last <= 32768:
        return
    row = tl.arange(0, BM)
    token = first + (0 if union_pages is None else row // G)
    head = kv_head * G + row % G
    valid = (row < G) if union_pages is None else ((token < tokens) & (base + token + 1 > 32768))
    ml = ((split * tokens + token) * (KV_HEADS * G) + head).to(tl.int64)
    keys = _fp8_operand_scratch(BN)
    values = _fp8_operand_scratch(BN)
    p_smem = gpu.alloc((BM, BN), tl.float8e4nv, layout=SHARED)
    q_base = q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H
    q_scratch = keys if BM == BN else _fp8_operand_scratch(BM)
    q, q_sc = _fp8_query(q_base, valid, q_scratch, Q_STRIDE_D, SCALE_LOG2, BM, MMA)
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    prefix = gpu.set_layout(tl.full((BM,), 0, tl.int32) + base + token + 1, row_layout)
    ancestors = None
    if TREE_VERIFY_ENABLED or tree_parents_packed != 0:
        tree = tree or tree_parents_packed != 0
        ancestors = tl.full((BM,), 0, tl.int32)
        if tree:
            ancestors = _fp8_tree_mask(lengths, tl.full((BM,), 0, tl.int32) + token, valid, tree, tree_parents_packed)
        ancestors = gpu.set_layout(ancestors, row_layout)
    m, l_sum, norm, acc = _fp8_accumulators(BM, MMA)
    masks = None
    ranks = None
    local_token = None
    if union_pages is None:
        schedule = selected_pages + (first * KV_HEADS + kv_head) * SPARSE_DECODE_TOP_PAGES
        end = (SPARSE_DECODE_TOP_PAGES - 1) * TILE_PER_PAGE + tl.cdiv((last - 1) % PAGE_SIZE + 1, BN)
    else:
        tl.static_assert(SPARSE_DECODE_TOP_PAGES == 32 and TILE_PER_PAGE == 4)
        entry = group * KV_HEADS + kv_head
        schedule = union_pages + entry * 256
        masks = union_tok_mask.to(tl.pointer_type(tl.uint16)) + entry * 256
        ranks = union_ranks.to(tl.pointer_type(tl.uint16)) + entry * 256
        local_token = gpu.set_layout(row // G, row_layout)
        end = tl.load(union_count + entry) * TILE_PER_PAGE
    m, l_sum, norm, _, acc = _flash_fp8_segment(
        cache, pages, layer, kv_head, split, end, prefix, last, q, q_sc,
        m, l_sum, norm, norm * 0.0, acc, keys, values, p_smem, KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS,
        BM, BN, STAGES, SPLITS, MMA, ".cg", False, True, schedule, ancestors, base, tree,
        scheduled_masks=masks, scheduled_ranks=ranks, tokens_in_tile=local_token,
    )
    scale = norm[:, None] * (1.0 / 64.0)
    a0, a1, a2, a3 = acc
    scaled = (a0.to(tl.float32) * scale, a1.to(tl.float32) * scale,
              a2.to(tl.float32) * scale, a3.to(tl.float32) * scale)
    _store_packed_partial(partial_m, partial_l, partial_acc, ml, valid, m, l_sum, scaled, MMA)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_fp8_reduce(
    partial_m, partial_l, partial_acc, out, tokens,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    Q_HEADS: tl.constexpr, SPLITS: tl.constexpr,
    gate_ptr=None, GATE_STRIDE_T: tl.constexpr = 0, GATE_STRIDE_H: tl.constexpr = 0,
    GATE_STRIDE_D: tl.constexpr = 1,
    slots=None, offsets=None, lengths=None, IS_RAGGED: tl.constexpr = False, SPARSE_SPLITS: tl.constexpr = 0,
    TREE_VERIFY_ENABLED: tl.constexpr = False,
):
    task = tl.program_id(0)
    token = task // (Q_HEADS * (256 // 32))
    if token >= tokens:
        return
    head = task // (256 // 32) % Q_HEADS
    col = (task % (256 // 32)) * 32 + tl.arange(0, 32)
    use_sparse = False
    active_splits = SPLITS
    if slots is not None or IS_RAGGED:
        base, _ = _fp8_decode_base(slots, offsets, lengths, IS_RAGGED, TREE_VERIFY_ENABLED)
        last = base + token + 1
        active_splits = tl.minimum(SPLITS, tl.maximum(1, tl.cdiv(last, 64)))
        if SPARSE_SPLITS > 0:
            use_sparse = last > 32768
    if SPARSE_SPLITS > 0 and use_sparse:
        result = _gqa_decode_packed_values(
            partial_m, partial_l, partial_acc, tokens, token, head, col, Q_HEADS, SPARSE_SPLITS,
        )
    else:
        result = _gqa_decode_packed_values(
            partial_m, partial_l, partial_acc, tokens, token, head, col, Q_HEADS, active_splits,
        )
    if gate_ptr is not None:
        gate = tl.load(gate_ptr + token * GATE_STRIDE_T + head * GATE_STRIDE_H + col * GATE_STRIDE_D)
        result = _fp8_attention_gate(result, gate, out.dtype.element_ty)
    tl.store(out + token * O_STRIDE_T + head * O_STRIDE_H + col * O_STRIDE_D, result)
