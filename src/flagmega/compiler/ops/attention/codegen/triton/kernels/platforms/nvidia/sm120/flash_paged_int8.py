# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 causal paged FlashAttention with INT8 tensor cores and FP32 softmax."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu
from triton.language.extra.cuda import libdevice


@triton.jit
def _reciprocal(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1,
    )


@triton.jit
def _quantize_rows(values):
    peak = tl.max(tl.abs(values), 1)
    scale = peak * (1.0 / 127.0)
    inv_peak = _reciprocal(tl.maximum(peak, 1.0e-30))
    inv_scale = 127.0 * inv_peak
    codes = libdevice.float2int_rn(values * inv_scale[:, None]).to(tl.int8)
    return codes, scale


@triton.jit
def _page_offset(pages, tile, layer, PAGE_SIZE: tl.constexpr, PLANE_SIZE: tl.constexpr,
                 LAYERS: tl.constexpr, BN: tl.constexpr):
    page = tl.load(pages + tile // (PAGE_SIZE // BN))
    return (page.to(tl.int64) * LAYERS + layer) * (2 * PLANE_SIZE)


@triton.jit
def _row_number(tile, kv_head, PAGE_SIZE: tl.constexpr, KV_HEADS: tl.constexpr, BN: tl.constexpr):
    return ((tile * BN) % PAGE_SIZE + tl.arange(0, BN)) * KV_HEADS + kv_head


@triton.jit
def _copy_tile(source, scratch, valid, BN: tl.constexpr, EVICTION: tl.constexpr, MASKED: tl.constexpr,
               WARPS: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 16], [2, 16], [WARPS, 1], [1, 0])
    rows = gpu.set_layout(source, gpu.SlicedEncoding(1, layout))
    col = gpu.set_layout(tl.arange(0, 256), gpu.SlicedEncoding(0, layout))
    ptr = rows[:, None] + col[None, :]
    if MASKED:
        mask = gpu.set_layout(valid, gpu.SlicedEncoding(1, layout))
        gpu.copy(ptr, scratch, [BN, 256], mask=mask[:, None], is_async=True, cache_modifier=".cg",
                 eviction_policy=EVICTION)
    else:
        gpu.copy(ptr, scratch, [BN, 256], is_async=True, cache_modifier=".cg", eviction_policy=EVICTION)
    gpu.async_commit_group()


@triton.jit
def _qk(query, q_scale, scratch, k_scale, valid, BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr,
        GROUP: tl.constexpr):
    q = gpu.set_layout(query.subslice(GROUP * 64, 64, dim=1).load(), gpu.DotOperandEncoding(0, MMA, 4))
    k = scratch.subslice(GROUP * 64, 64, dim=1).load().to(tl.int8, bitcast=True)
    scale = tl.load(k_scale + GROUP, valid, 0).to(tl.float32)
    zero = gpu.set_layout(tl.full((BM, BN), 0, tl.int32), MMA)
    scale = gpu.set_layout(scale, gpu.SlicedEncoding(0, MMA))
    q_sc = q_scale.subslice(GROUP, 1, dim=0).load().reshape(BM)
    q_sc = gpu.set_layout(q_sc, gpu.SlicedEncoding(1, MMA))
    return tl.dot(q, tl.trans(k), zero, out_dtype=tl.int32).to(tl.float32) * scale[None, :] * q_sc[:, None]


@triton.jit
def _pv(p, scratch, v_scale, valid, acc, BM: tl.constexpr, MMA: tl.constexpr, GROUP: tl.constexpr):
    v = scratch.subslice(GROUP * 64, 64, dim=1).load().to(tl.int8, bitcast=True)
    scale = tl.load(v_scale + GROUP, valid, 0).to(tl.float32)
    scale = gpu.set_layout(scale, gpu.SlicedEncoding(0, MMA))
    p_i8, p_scale = _quantize_rows(p * scale[None, :])
    p_i8 = gpu.set_layout(p_i8, gpu.DotOperandEncoding(0, MMA, 4))
    zero = gpu.set_layout(tl.full((BM, 64), 0, tl.int32), MMA)
    product = tl.dot(p_i8, v, zero, out_dtype=tl.int32).to(tl.float32)
    return tl.fma(product, p_scale[:, None], acc)


@triton.jit
def _flash_int8_loop(
    cache, pages, layer, kv_head, start, end, q_prefix, max_prefix, q, q_sc, m, l_sum, acc,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    MMA: tl.constexpr, MASKED: tl.constexpr, EVICTION: tl.constexpr, STEP: tl.constexpr = 1,
):
    tl.static_assert(STAGES == 1 or STAGES == 2)
    plane_size: tl.constexpr = STORAGE_ROWS * KV_HEADS * 256
    scale_offset: tl.constexpr = PAGE_SIZE * KV_HEADS * 256
    shared: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    warps: tl.constexpr = 4 if STEP > 1 else 8
    keys = gpu.alloc((BN, 256), tl.uint8, layout=shared)
    values = gpu.alloc((BN, 256), tl.uint8, layout=shared)
    prob = gpu.alloc((BM, BN), tl.float16, layout=shared)
    for tile in tl.range(start, end, STEP, num_stages=STAGES):
        offset = _page_offset(pages, tile, layer, PAGE_SIZE, plane_size, LAYERS, BN)
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        pos = tile * BN + tl.arange(0, BN)
        valid = pos < max_prefix if MASKED else tl.full((BN,), True, tl.int1)
        key = cache + offset
        value = key + plane_size
        _copy_tile(key + row * 256, keys, valid, BN, EVICTION, MASKED, warps)
        _copy_tile(value + row * 256, values, valid, BN, EVICTION, MASKED, warps)
        gpu.async_wait_group(1)
        tl.debug_barrier()
        k_sc = (key + scale_offset).to(tl.pointer_type(tl.float16)) + row * 4
        scores = _qk(q, q_sc, keys, k_sc, valid, BM, BN, MMA, 0)
        for g in tl.static_range(1, 4):
            scores += _qk(q, q_sc, keys, k_sc, valid, BM, BN, MMA, g)
        if MASKED:
            col = gpu.set_layout(pos, gpu.SlicedEncoding(0, MMA))
            causal = (col[None, :] < q_prefix[:, None]) & (col[None, :] < max_prefix)
            scores = tl.where(causal, scores, -float("inf"))
        tile_max = tl.max(scores, 1)
        has_valid = tile_max > -float("inf")
        new_m = tl.maximum(m, tile_max)
        safe_m = tl.where(new_m == -float("inf"), 0.0, new_m) if MASKED else new_m
        alpha = tl.where(has_valid, tl.exp2(m - safe_m), 1.0) if STEP > 1 else tl.exp2(m - safe_m)
        p = tl.exp2(scores - safe_m[:, None])
        next_l = l_sum * alpha + tl.sum(p, 1)
        l_sum = tl.where(has_valid, next_l, l_sum) if STEP > 1 else next_l
        prob.store(p.to(tl.float16))
        gpu.async_wait_group(0)
        tl.debug_barrier()
        v_sc = (value + scale_offset).to(tl.pointer_type(tl.float16)) + row * 4
        updated = ()
        for g in tl.static_range(4):
            p_local = gpu.set_layout(prob.load(), MMA).to(tl.float32)
            update = _pv(p_local, values, v_sc, valid, acc[g] * alpha[:, None], BM, MMA, g)
            updated += (tl.where(has_valid[:, None], update, acc[g]) if STEP > 1 else update,)
        tl.debug_barrier()
        acc = updated
        m = new_m
    return m, l_sum, acc


@triton.jit
def _quantize_query(q_base, valid, stride: tl.constexpr, scale_log2: tl.constexpr, BM: tl.constexpr, MMA: tl.constexpr):
    shared: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    q = gpu.alloc((BM, 256), tl.int8, layout=shared)
    sc_layout: tl.constexpr = gpu.swizzled_shared_layout(1, 1, 1, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    q_sc = gpu.alloc((4, BM), tl.float32, layout=sc_layout)
    col = tl.arange(0, 64)
    for g in tl.static_range(4):
        values = tl.load(q_base[:, None] + (g * 64 + col[None, :]) * stride, valid[:, None], 0)
        codes, scale = _quantize_rows(values.to(tl.float32))
        q.subslice(g * 64, 64, dim=1).store(codes)
        q_sc.subslice(g, 1, dim=0).store((scale * scale_log2)[None, :])
    return q, q_sc


@triton.jit
def _flash_accumulators(BM: tl.constexpr, MMA: tl.constexpr):
    row: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    m = gpu.set_layout(tl.full((BM,), -float("inf"), tl.float32), row)
    l_sum = gpu.set_layout(tl.full((BM,), 0.0, tl.float32), row)
    zero = gpu.set_layout(tl.full((BM, 64), 0.0, tl.float32), MMA)
    return m, l_sum, (zero, zero, zero, zero)


@triton.jit
def flash_paged_int8_g64_sm120(
    q_ptr, cache, pages, slots, offsets, lengths, out, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr,
):
    tl.static_assert(PAGE_SIZE % BN == 0 and BM % G == 0)
    Q_STEP: tl.constexpr = BM // G
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [1, 8], [16, 8])
    ROW: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    task = tl.program_id(0)
    if task >= tl.cdiv(tokens, Q_STEP) * KV_HEADS:
        return
    kv_head = task % KV_HEADS
    q_first = task // KV_HEADS * Q_STEP
    row = tl.arange(0, BM)
    token = q_first + row // G
    head = kv_head * G + row % G
    valid = token < tokens
    q_base = q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H
    q, q_sc = _quantize_query(q_base, valid, Q_STRIDE_D, SCALE_LOG2, BM, MMA)

    q_prefix = gpu.set_layout(base + token + 1, ROW)
    max_prefix = base + tl.minimum(q_first + Q_STEP, tokens)
    interior = (base + q_first + 1) // BN
    m, l_sum, acc = _flash_accumulators(BM, MMA)
    m, l_sum, acc = _flash_int8_loop(
        cache, pages, layer, kv_head, 0, interior, q_prefix, max_prefix, q, q_sc, m, l_sum, acc,
        KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, STAGES, MMA, False, "",
    )
    m, l_sum, acc = _flash_int8_loop(
        cache, pages, layer, kv_head, interior, tl.cdiv(max_prefix, BN), q_prefix, max_prefix, q, q_sc, m, l_sum, acc,
        KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, 1, MMA, True, "",
    )
    inv_l = _reciprocal(tl.where(l_sum > 0.0, l_sum, 1.0))
    o_base = out + token * O_STRIDE_T + head * O_STRIDE_H
    col = tl.arange(0, 64)
    for g in tl.static_range(4):
        tl.store(o_base[:, None] + (g * 64 + col[None, :]) * O_STRIDE_D, acc[g] * inv_l[:, None], valid[:, None])
