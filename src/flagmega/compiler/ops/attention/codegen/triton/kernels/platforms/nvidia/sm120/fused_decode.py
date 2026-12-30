# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 single-launch fused GQA decode (QK-RMSNorm + RoPE + KV update + paged attn + gate + optional Q8_1)."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl
from triton.language.extra.cuda import libdevice

from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.common.iq4_xs.packets import (
    _iq4_quantize_four,
)


@triton.jit
def _norm_rope_packed(
    source,
    weight,
    rope_table_row,
    dim,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    EPSILON: tl.constexpr,
    WEIGHT_BIAS: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
):
    """Apply FP32 RMSNorm (bf16 cast) and packed-table RoPE to one head vector."""
    half: tl.constexpr = ROTARY_DIM // 2
    value = tl.load(source + dim).to(tl.float32)
    weight_value = tl.load(weight + dim).to(tl.float32) + WEIGHT_BIAS
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=0) * (1.0 / HEAD_DIM) + EPSILON)
    norm = (value * inv_rms * weight_value).to(tl.bfloat16).to(tl.float32)

    rotated_dim = dim < ROTARY_DIM
    partner_dim = dim ^ half
    partner = tl.load(source + partner_dim, rotated_dim, 0.0, cache_modifier=".ca").to(tl.float32)
    partner_weight = tl.load(weight + partner_dim, rotated_dim, 0.0, cache_modifier=".ca").to(tl.float32) + WEIGHT_BIAS
    partner_norm = (partner * inv_rms * partner_weight).to(tl.bfloat16).to(tl.float32)

    idx = tl.where(dim < half, dim, dim - half)
    cos_val = tl.load(rope_table_row + idx, rotated_dim, 0.0).to(tl.float32)
    sin_val = tl.load(rope_table_row + half + idx, rotated_dim, 0.0).to(tl.float32)
    rotated = tl.where(dim < half, -partner_norm, partner_norm)
    if ROUND_PRODUCTS:
        rotary = (
            norm.to(tl.bfloat16) * cos_val.to(tl.bfloat16)
            + rotated.to(tl.bfloat16) * sin_val.to(tl.bfloat16)
        ).to(tl.float32)
    else:
        rotary = libdevice.mul_rn(norm, cos_val) + libdevice.mul_rn(rotated, sin_val)
    result = tl.where(rotated_dim, rotary, norm)
    return result.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _page_base(
    table,
    logical_page,
    layer_id,
    NUM_PAGES: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    KV_STRIDE: tl.constexpr,
):
    physical_page = tl.load(table + logical_page)
    physical_page = tl.minimum(tl.maximum(physical_page, 0), NUM_PAGES - 1).to(tl.int64)
    return (physical_page * NUM_LAYERS + layer_id) * (2 * BLOCK_SIZE * KV_STRIDE)


@triton.jit
def _slot_key_offset(
    slot,
    layer_id,
    kv_head,
    dim,
    NUM_LAYERS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    kv_stride: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    page = (slot // BLOCK_SIZE).to(tl.int64)
    offset = (slot % BLOCK_SIZE).to(tl.int64)
    return ((page * NUM_LAYERS + layer_id) * 2 * BLOCK_SIZE + offset) * kv_stride + kv_head * HEAD_DIM + dim


@triton.jit
def _quantize_smem_head_q8(
    smem,
    packed_out_row,
    scales_out_row,
    head,
    HEAD_DIM: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    EXACT_DIV: tl.constexpr,
):
    """Quantize HEAD_DIM bf16 elements in shared memory into IQ4-ordered Q8_1."""
    tl.debug_barrier()
    q_layout: tl.constexpr = tle.gpu.BlockEncoding([1, 1], [4, 8], [NUM_WARPS, 1], [1, 0])
    slots: tl.constexpr = 4 * NUM_WARPS
    groups_per_head: tl.constexpr = HEAD_DIM // 32
    group_local = tle.gpu.set_layout(tl.arange(0, slots), tle.gpu.SlicedEncoding(1, q_layout))[:, None]
    lane = tle.gpu.set_layout(tl.arange(0, 8), tle.gpu.SlicedEncoding(0, q_layout))[None, :]
    valid = group_local < groups_per_head
    elem = tl.where(valid, group_local * 32 + lane * 4, 0)
    base_ptr = tle.gpu.local_ptr(smem, (0,))
    a = tl.load(base_ptr + elem, valid, 0.0).to(tl.float32)
    b = tl.load(base_ptr + elem + 1, valid, 0.0).to(tl.float32)
    c = tl.load(base_ptr + elem + 2, valid, 0.0).to(tl.float32)
    d = tl.load(base_ptr + elem + 3, valid, 0.0).to(tl.float32)
    word, scale, slot = _iq4_quantize_four(a, b, c, d, lane, EXACT_DIV)
    out_group = head * groups_per_head + group_local
    tl.store(packed_out_row + out_group * 8 + slot, word, valid)
    tl.store(scales_out_row + out_group + lane * 0, scale, valid & (lane == 0))


@triton.jit(do_not_specialize=["layer_id"])
def gqa_decode_fused_single_row(
    q_src,
    gate_src,
    k_src,
    v_src,
    q_weight,
    k_weight,
    rope_table,
    cache,
    query_start_loc,
    seq_lens,
    slot_mapping,
    block_table,
    out_or_packed,
    scales_out,
    layer_id,
    INTERLEAVED_Q_GATE: tl.constexpr,
    IS_RAGGED: tl.constexpr,
    EMIT_Q8_1: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    Q_WB: tl.constexpr,
    K_WB: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
):
    """Single-token (M=1) fused QK-norm + RoPE + KV write + paged attn + sigmoid gate (+ Q8_1)."""
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    row = tle.gpu.set_layout(tl.arange(0, BLOCK_N), row_layout)
    head = tl.program_id(0)
    group_size: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    kv_head = head // group_size
    kv_stride: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    value_stride: tl.constexpr = BLOCK_SIZE * kv_stride

    if INTERLEAVED_Q_GATE:
        q_ptr = q_src + (2 * head) * HEAD_DIM
        gate_ptr = q_src + (2 * head + 1) * HEAD_DIM
    else:
        q_ptr = q_src + head * HEAD_DIM
        gate_ptr = gate_src + head * HEAD_DIM

    q = _norm_rope_packed(q_ptr, q_weight, rope_table, dim, HEAD_DIM, ROTARY_DIM, Q_EPS, Q_WB, ROUND_PRODUCTS)
    k = _norm_rope_packed(
        k_src + kv_head * HEAD_DIM, k_weight, rope_table, dim, HEAD_DIM, ROTARY_DIM, K_EPS, K_WB, ROUND_PRODUCTS,
    )
    k_cast = k.to(cache.dtype.element_ty)
    v_cast = tl.load(v_src + kv_head * HEAD_DIM + dim).to(cache.dtype.element_ty)

    if IS_RAGGED:
        kv_length = tl.load(seq_lens)
        prior_len = kv_length - 1
        cur_slot = tl.load(slot_mapping)
        if (head % group_size == 0) & (cur_slot >= 0) & (cur_slot < NUM_PAGES * BLOCK_SIZE):
            off = _slot_key_offset(cur_slot, layer_id, kv_head, dim, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM)
            tl.store(cache + off, k_cast)
            tl.store(cache + off + value_stride, v_cast)
    else:
        prior_len = tl.load(seq_lens)
        if head % group_size == 0:
            page = _page_base(
                block_table, prior_len // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, kv_stride,
            )
            off = page + (prior_len % BLOCK_SIZE) * kv_stride + kv_head * HEAD_DIM + dim
            tl.store(cache + off, k_cast)
            tl.store(cache + off + value_stride, v_cast)
        if head == 0:
            tl.store(slot_mapping, prior_len.to(tl.int64))
            tl.store(query_start_loc, 0)
            tl.store(query_start_loc + 1, 1)

    k_cur = k_cast.to(tl.float32)
    v_cur = v_cast.to(tl.float32)
    log2e: tl.constexpr = 1.4426950408889634
    score_cur = tl.sum(q * k_cur, axis=0) * SCALE
    row_max = tl.where(row == 0, score_cur, -float("inf"))
    row_sum = (row == 0).to(tl.float32)
    row_acc = tl.where(row[:, None] == 0, v_cur[None, :], 0.0)

    for start in tl.range(0, prior_len, BLOCK_N, num_stages=NUM_STAGES):
        page = _page_base(block_table, start // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, kv_stride)
        valid = start + row < prior_len
        token = start % BLOCK_SIZE + row
        key_addr = cache + page + (token * kv_stride)[:, None] + (kv_head * HEAD_DIM + dim)[None, :]
        k_tile = tl.load(key_addr, valid[:, None], 0.0).to(tl.float32)
        score = tl.sum(k_tile * q[None, :], axis=1) * SCALE
        score = tl.where(valid, score, -float("inf"))
        new_max = tl.maximum(row_max, score)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2((row_max - safe_max) * log2e)
        prob = tl.exp2((score - safe_max) * log2e)
        v_tile = tl.load(key_addr + value_stride, valid[:, None], 0.0).to(tl.float32)
        row_acc = row_acc * alpha[:, None] + prob[:, None] * v_tile
        row_sum = row_sum * alpha + prob
        row_max = new_max

    final_max = tl.max(row_max, axis=0)
    row_weight = tl.exp2((row_max - final_max) * log2e)
    final_sum = tl.sum(row_sum * row_weight, axis=0)
    final_acc = tl.sum(row_acc * row_weight[:, None], axis=0)
    attn = (final_acc / final_sum).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(tl.load(gate_ptr + dim).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    gated = (attn * sigmoid).to(tl.bfloat16)

    if EMIT_Q8_1:
        smem = tle.gpu.alloc((HEAD_DIM,), tl.bfloat16, layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
        tl.store(tle.gpu.local_ptr(smem, (0,)) + dim, gated)
        _quantize_smem_head_q8(smem, out_or_packed, scales_out, head, HEAD_DIM, NUM_WARPS, EXACT_DIV)
    else:
        tl.store(out_or_packed + head * HEAD_DIM + dim, gated)


@triton.jit
def _store_gated_heads(
    f_accs,
    f_sums,
    q_src,
    gate_src,
    out_or_packed,
    scales_out,
    dim,
    head_base,
    m_idx,
    HEADS_PER_CTA: tl.constexpr,
    INTERLEAVED_Q_GATE: tl.constexpr,
    EMIT_Q8_1: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    Q_ROW_STRIDE: tl.constexpr,
    GATE_ROW_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
):
    if EMIT_Q8_1:
        smem = tle.gpu.alloc((HEAD_DIM,), tl.bfloat16, layout=None, nv_mma_shared_layout=False, alignment_bytes=16)
    for h in tl.static_range(HEADS_PER_CTA):
        q_head = head_base + h
        if INTERLEAVED_Q_GATE:
            gate_ptr = q_src + m_idx * Q_ROW_STRIDE + (2 * q_head + 1) * HEAD_DIM
        else:
            gate_ptr = gate_src + m_idx * GATE_ROW_STRIDE + q_head * HEAD_DIM
        attn = (f_accs[h] / f_sums[h]).to(tl.bfloat16).to(tl.float32)
        sigmoid = tl.sigmoid(tl.load(gate_ptr + dim).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        gated = (attn * sigmoid).to(tl.bfloat16)
        if EMIT_Q8_1:
            tl.store(tle.gpu.local_ptr(smem, (0,)) + dim, gated)
            _quantize_smem_head_q8(
                smem,
                out_or_packed + m_idx * OUT_ROW_STRIDE,
                scales_out + m_idx * SCALES_ROW_STRIDE,
                q_head, HEAD_DIM, NUM_WARPS, EXACT_DIV,
            )
            tl.debug_barrier()
        else:
            tl.store(out_or_packed + m_idx * OUT_ROW_STRIDE + q_head * HEAD_DIM + dim, gated)


@triton.jit(do_not_specialize=["layer_id"])
def gqa_decode_fused_multi_row(
    q_src,
    gate_src,
    k_src,
    v_src,
    q_weight,
    k_weight,
    rope_table,
    cache,
    query_start_loc,
    seq_lens,
    slot_mapping,
    block_table,
    out_or_packed,
    scales_out,
    layer_id,
    ROWS: tl.constexpr,
    INTERLEAVED_Q_GATE: tl.constexpr,
    IS_RAGGED: tl.constexpr,
    EMIT_Q8_1: tl.constexpr,
    EXACT_DIV: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    NUM_LAYERS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_WARPS: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
    Q_EPS: tl.constexpr,
    K_EPS: tl.constexpr,
    Q_WB: tl.constexpr,
    K_WB: tl.constexpr,
    ROUND_PRODUCTS: tl.constexpr,
    Q_ROW_STRIDE: tl.constexpr,
    GATE_ROW_STRIDE: tl.constexpr,
    KV_ROW_STRIDE: tl.constexpr,
    ROPE_ROW_STRIDE: tl.constexpr,
    OUT_ROW_STRIDE: tl.constexpr,
    SCALES_ROW_STRIDE: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr = 1,
):
    """Multi-row (2<=M<=16) causal fused GQA decode sharing K/V across HEADS_PER_CTA query heads."""
    kv_layout: tl.constexpr = tle.gpu.BlockEncoding([1, HEAD_DIM // 32], [1, 32], [NUM_WARPS, 1], [1, 0])
    vec_layout: tl.constexpr = tle.gpu.SlicedEncoding(0, kv_layout)
    row_layout: tl.constexpr = tle.gpu.SlicedEncoding(1, kv_layout)
    dim = tle.gpu.set_layout(tl.arange(0, HEAD_DIM), vec_layout)
    row = tle.gpu.set_layout(tl.arange(0, BLOCK_N), row_layout)
    head_block = tl.program_id(0)
    m_idx = tl.program_id(1)
    head_base = head_block * HEADS_PER_CTA
    group_size: tl.constexpr = NUM_Q_HEADS // NUM_KV_HEADS
    tl.static_assert(group_size % HEADS_PER_CTA == 0)
    kv_head = head_base // group_size
    kv_stride: tl.constexpr = NUM_KV_HEADS * HEAD_DIM
    value_stride: tl.constexpr = BLOCK_SIZE * kv_stride
    log2e: tl.constexpr = 1.4426950408889634

    if IS_RAGGED:
        kv_length = tl.load(seq_lens)
        prior_len = kv_length - ROWS
    else:
        prior_len = tl.load(seq_lens)

    qs = ()
    for h in tl.static_range(HEADS_PER_CTA):
        q_head = head_base + h
        if INTERLEAVED_Q_GATE:
            q_ptr = q_src + m_idx * Q_ROW_STRIDE + (2 * q_head) * HEAD_DIM
        else:
            q_ptr = q_src + m_idx * Q_ROW_STRIDE + q_head * HEAD_DIM
        qh = _norm_rope_packed(
            q_ptr, q_weight, rope_table + m_idx * ROPE_ROW_STRIDE, dim,
            HEAD_DIM, ROTARY_DIM, Q_EPS, Q_WB, ROUND_PRODUCTS,
        ).to(tl.bfloat16)
        qs += (qh,)

    if head_base % group_size == 0:
        k_self = _norm_rope_packed(
            k_src + m_idx * KV_ROW_STRIDE + kv_head * HEAD_DIM, k_weight,
            rope_table + m_idx * ROPE_ROW_STRIDE, dim,
            HEAD_DIM, ROTARY_DIM, K_EPS, K_WB, ROUND_PRODUCTS,
        ).to(cache.dtype.element_ty)
        v_self = tl.load(v_src + m_idx * KV_ROW_STRIDE + kv_head * HEAD_DIM + dim).to(cache.dtype.element_ty)
        if IS_RAGGED:
            cur_slot = tl.load(slot_mapping + m_idx)
            if (cur_slot >= 0) & (cur_slot < NUM_PAGES * BLOCK_SIZE):
                off = _slot_key_offset(cur_slot, layer_id, kv_head, dim, NUM_LAYERS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_DIM)
                tl.store(cache + off, k_self)
                tl.store(cache + off + value_stride, v_self)
        else:
            pos_m = prior_len + m_idx
            page = _page_base(block_table, pos_m // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, kv_stride)
            off = page + (pos_m % BLOCK_SIZE) * kv_stride + kv_head * HEAD_DIM + dim
            tl.store(cache + off, k_self)
            tl.store(cache + off + value_stride, v_self)
            if head_block == 0 and m_idx == 0:
                tl.store(slot_mapping, prior_len.to(tl.int64))
                tl.store(query_start_loc, 0)
                tl.store(query_start_loc + 1, ROWS)

    init_m = tle.gpu.set_layout(tl.full((BLOCK_N,), -float("inf"), tl.float32), row_layout)
    init_s = tle.gpu.set_layout(tl.zeros((BLOCK_N,), tl.float32), row_layout)
    init_a = tle.gpu.set_layout(tl.zeros((BLOCK_N, HEAD_DIM), tl.float32), kv_layout)
    row_maxs, row_sums, row_accs = (), (), ()
    for _h in tl.static_range(HEADS_PER_CTA):
        row_maxs += (init_m,)
        row_sums += (init_s,)
        row_accs += (init_a,)

    for start in tl.range(0, prior_len, BLOCK_N, num_stages=NUM_STAGES):
        page = _page_base(block_table, start // BLOCK_SIZE, layer_id, NUM_PAGES, NUM_LAYERS, BLOCK_SIZE, kv_stride)
        valid = start + row < prior_len
        token = start % BLOCK_SIZE + row
        key_addr = cache + page + (token * kv_stride)[:, None] + (kv_head * HEAD_DIM + dim)[None, :]
        k_tile = tl.load(key_addr, valid[:, None], 0.0).to(tl.float32)
        v_tile = tl.load(key_addr + value_stride, valid[:, None], 0.0).to(tl.float32)
        n_maxs, n_sums, n_accs = (), (), ()
        for h in tl.static_range(HEADS_PER_CTA):
            q_f32 = qs[h].to(tl.float32)
            score = tl.where(valid, tl.sum(k_tile * q_f32[None, :], axis=1) * SCALE, -float("inf"))
            rm = row_maxs[h]
            new_max = tl.maximum(rm, score)
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2((rm - safe_max) * log2e)
            prob = tl.exp2((score - safe_max) * log2e)
            n_accs += (row_accs[h] * alpha[:, None] + prob[:, None] * v_tile,)
            n_sums += (row_sums[h] * alpha + prob,)
            n_maxs += (new_max,)
        row_maxs, row_sums, row_accs = n_maxs, n_sums, n_accs

    f_maxs, f_sums, f_accs = (), (), ()
    for h in tl.static_range(HEADS_PER_CTA):
        fm = tl.max(row_maxs[h], axis=0)
        safe_fm = tl.where(fm == -float("inf"), 0.0, fm)
        rw = tl.exp2((row_maxs[h] - safe_fm) * log2e)
        f_maxs += (fm,)
        f_sums += (tl.sum(row_sums[h] * rw, axis=0),)
        f_accs += (tl.sum(row_accs[h] * rw[:, None], axis=0),)

    for j in tl.static_range(ROWS):
        if j <= m_idx:
            kj = _norm_rope_packed(
                k_src + j * KV_ROW_STRIDE + kv_head * HEAD_DIM, k_weight,
                rope_table + j * ROPE_ROW_STRIDE, dim,
                HEAD_DIM, ROTARY_DIM, K_EPS, K_WB, ROUND_PRODUCTS,
            ).to(cache.dtype.element_ty).to(tl.float32)
            vj = tl.load(v_src + j * KV_ROW_STRIDE + kv_head * HEAD_DIM + dim).to(cache.dtype.element_ty).to(tl.float32)
            nf_m, nf_s, nf_a = (), (), ()
            for h in tl.static_range(HEADS_PER_CTA):
                sj = tl.sum(qs[h].to(tl.float32) * kj, axis=0) * SCALE
                nm = tl.maximum(f_maxs[h], sj)
                a_old = tl.exp2((f_maxs[h] - nm) * log2e)
                p_new = tl.exp2((sj - nm) * log2e)
                nf_a += (f_accs[h] * a_old + p_new * vj,)
                nf_s += (f_sums[h] * a_old + p_new,)
                nf_m += (nm,)
            f_maxs, f_sums, f_accs = nf_m, nf_s, nf_a

    _store_gated_heads(
        f_accs, f_sums, q_src, gate_src, out_or_packed, scales_out, dim, head_base, m_idx,
        HEADS_PER_CTA, INTERLEAVED_Q_GATE, EMIT_Q8_1, EXACT_DIV, HEAD_DIM, NUM_WARPS,
        Q_ROW_STRIDE, GATE_ROW_STRIDE, OUT_ROW_STRIDE, SCALES_ROW_STRIDE,
    )


@triton.jit
def gqa_advance_seq_kernel(seq_lens, ROWS: tl.constexpr):
    tl.store(seq_lens, tl.load(seq_lens) + ROWS)
