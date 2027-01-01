# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM120 paged GQA with scaled FP4 QK and FP8 PV tensor cores."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from ....portable.pack_nvfp4 import load_nvfp4_kv, pack_nvfp4_rows, wht16
from .flash_paged_fp8 import _fp8_accumulators, _fp8_attention_gate, _scheduled_fp8_tile, _sparse_page_list
from .flash_paged_int8 import _page_offset, _reciprocal, _row_number


@triton.jit
def _nvfp4_query(q_base, valid, STRIDE: tl.constexpr, WHT: tl.constexpr, BM: tl.constexpr):
    regular: tl.constexpr = gpu.BlockEncoding([1, 4], [2, 16], [4, 1], [1, 0])
    base = gpu.set_layout(q_base, gpu.SlicedEncoding(1, regular))
    live = gpu.set_layout(valid, gpu.SlicedEncoding(1, regular))
    col = gpu.set_layout(tl.arange(0, 256), gpu.SlicedEncoding(0, regular))
    q = tl.load(base[:, None] + col[None, :] * STRIDE, live[:, None], 0).to(tl.float32)
    if WHT:
        q = wht16(q, BM)
        q = gpu.set_layout(q, regular)
    codes, scales, global_scale = pack_nvfp4_rows(q, BM)
    return codes, scales, global_scale.to(tl.float32)


@triton.jit
def _nvfp4_operand_scratch(BN: tl.constexpr):
    CODE_LAYOUT: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    SCALE_LAYOUT: tl.constexpr = gpu.swizzled_shared_layout(1, 1, 1, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    codes = ()
    scales = ()
    for _ in tl.static_range(4):
        codes += (gpu.alloc((BN, 32), tl.uint8, layout=CODE_LAYOUT),)
        scales += (gpu.alloc((BN, 4), tl.uint8, layout=SCALE_LAYOUT),)
    return codes, scales


@triton.jit
def _copy_nvfp4_tile(plane, row, valid, dst, ROWS: tl.constexpr, BN: tl.constexpr, CACHE: tl.constexpr):
    CODE_LOAD: tl.constexpr = gpu.BlockEncoding([1, 16], [16, 2], [4, 1], [1, 0])
    SCALE_LOAD: tl.constexpr = gpu.BlockEncoding([1, 4], [32, 1], [4, 1], [1, 0])
    code_row = gpu.set_layout(row, gpu.SlicedEncoding(1, CODE_LOAD))
    scale_row = gpu.set_layout(row, gpu.SlicedEncoding(1, SCALE_LOAD))
    code_col = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, CODE_LOAD))
    scale_col = gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(0, SCALE_LOAD))
    code_mask = gpu.set_layout(valid, gpu.SlicedEncoding(1, CODE_LOAD))[:, None] if valid is not None else None
    scale_mask = gpu.set_layout(valid, gpu.SlicedEncoding(1, SCALE_LOAD))[:, None] if valid is not None else None
    codes, scales = dst
    for part in tl.static_range(4):
        code_ptr = plane + code_row[:, None] * 128 + part * 32 + code_col[None, :]
        scale_ptr = plane + ROWS * 128 + scale_row[:, None] * 16 + part * 4 + scale_col[None, :]
        gpu.copy(code_ptr, codes[part], [BN, 32], mask=code_mask, is_async=True, cache_modifier=CACHE)
        # Individual scale copies are four bytes per row. cp.async.cg needs 16 bytes.
        gpu.copy(scale_ptr, scales[part], [BN, 4], mask=scale_mask, is_async=True, cache_modifier=".ca")
    gpu.async_commit_group()


@triton.jit
def _nvfp4_value_part(code, scale, MMA: tl.constexpr, BN: tl.constexpr):
    V: tl.constexpr = gpu.DotOperandEncoding(1, MMA, 4)
    layout: tl.constexpr = gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
    dim = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, layout))
    code_idx = tl.broadcast_to(dim[None, :] // 2, (BN, 64))
    scale_idx = tl.broadcast_to(dim[None, :] // 16, (BN, 64))
    code = tl.gather(gpu.set_layout(code, layout), code_idx, 1)
    scale = tl.gather(gpu.set_layout(scale, layout), scale_idx, 1)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.u8.u32 p, $1; cvt.rn.f16x2.e2m1x2 $0, p; }",
        constraints="=r,r", args=[code.to(tl.uint32)], dtype=tl.uint32, is_pure=True, pack=1,
    )
    value = (packed >> (16 * (dim[None, :] % 2))).to(tl.uint16).to(tl.float16, bitcast=True)
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float16) * 0.125
    return gpu.set_layout((value * scale).to(tl.float8e4nv), V)


@triton.jit
def _nvfp4_query_parts(q_base, valid, STRIDE: tl.constexpr, WHT: tl.constexpr, BM: tl.constexpr):
    codes, scales, global_scale = _nvfp4_query(q_base, valid, STRIDE, WHT, BM)
    code_parts = ()
    scale_parts = ()
    for part in tl.static_range(4):
        cols = tl.broadcast_to(tl.arange(0, 32)[None, :] + part * 32, (BM, 32))
        groups = tl.broadcast_to(tl.arange(0, 4)[None, :] + part * 4, (BM, 4))
        code_parts += (tl.gather(codes, cols, 1),)
        scale_parts += (tl.gather(scales, groups, 1),)
    return code_parts, scale_parts, global_scale


@triton.jit
def _stage_nvfp4_query(q, BM: tl.constexpr):
    q_codes, q_scales, q_global = q
    code_scratch, scale_scratch = _nvfp4_operand_scratch(BM)
    for part in tl.static_range(4):
        code_scratch[part].store(q_codes[part])
        scale_scratch[part].store(q_scales[part].to(tl.uint8, bitcast=True))
    tl.debug_barrier()
    return code_scratch, scale_scratch, q_global


@triton.jit
def _nvfp4_segment(
    cache, pages, layer, kv_head, start, end, prefix, last, q, m, denom, norm, acc,
    keys, values, p_smem,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr, LAYERS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, MMA: tl.constexpr, STAGES: tl.constexpr,
    SCALE_LOG2: tl.constexpr, STEP: tl.constexpr, MASKED: tl.constexpr, PREFILL: tl.constexpr, schedule=None,
    SHARED_QUERY: tl.constexpr = False,
):
    ROWS: tl.constexpr = PAGE_SIZE * KV_HEADS
    PLANE: tl.constexpr = STORAGE_ROWS * KV_HEADS * 256
    CACHE: tl.constexpr = ".ca" if PREFILL else ".cg"
    ROW: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    COL: tl.constexpr = gpu.SlicedEncoding(0, MMA)
    P: tl.constexpr = gpu.DotOperandEncoding(0, MMA, 4)
    QK: tl.constexpr = gpu.BlockEncoding([1, 4], [4, 8], [4, 1], [1, 0])
    DTYPE: tl.constexpr = tl.float32 if PREFILL else tl.float16
    col = gpu.set_layout(tl.arange(0, BN), COL)
    q_codes, q_scales, q_global = q
    qk_scale = gpu.set_layout(q_global * SCALE_LOG2, ROW)
    key_codes, key_scales = keys
    val_codes, val_scales = values
    if start < end:
        tile = _scheduled_fp8_tile(schedule, start, PAGE_SIZE // BN)
        key = cache + _page_offset(pages, tile, layer, PAGE_SIZE, PLANE, LAYERS, BN)
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        live = tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_nvfp4_tile(key, row, live, keys, ROWS, BN, CACHE)
    for i in tl.range(start, end, STEP, num_stages=STAGES):
        tile = _scheduled_fp8_tile(schedule, i, PAGE_SIZE // BN)
        key = cache + _page_offset(pages, tile, layer, PAGE_SIZE, PLANE, LAYERS, BN)
        value = key + PLANE
        row = _row_number(tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
        live = tile * BN + tl.arange(0, BN) < last if MASKED else None
        _copy_nvfp4_tile(value, row, live, values, ROWS, BN, CACHE)
        row_mma = gpu.set_layout(row, COL)
        col_live = tile * BN + col < last if MASKED else None
        kg_ptr = (key + ROWS * 144).to(tl.pointer_type(tl.float16)) + row_mma
        kg = tl.load(kg_ptr, col_live, 0 if MASKED else None).to(tl.float32)
        gpu.async_wait_group(1)
        tl.debug_barrier()
        scores = gpu.set_layout(tl.zeros((BM, BN), tl.float32), QK)
        for part in tl.static_range(4):
            k = tl.trans(key_codes[part].load())
            ks = gpu.set_layout(key_scales[part].load().to(tl.float8e4nv, bitcast=True), QK)
            code = q_codes[part].load() if SHARED_QUERY else q_codes[part]
            scale = q_scales[part].load().to(tl.float8e4nv, bitcast=True) if SHARED_QUERY else q_scales[part]
            qs = gpu.set_layout(scale, QK)
            scores = tl.dot_scaled(code, qs, "e2m1", k, ks, "e2m1", scores)
        tl.debug_barrier()
        if i + STEP < end:
            next_tile = _scheduled_fp8_tile(schedule, i + STEP, PAGE_SIZE // BN)
            next_key = cache + _page_offset(pages, next_tile, layer, PAGE_SIZE, PLANE, LAYERS, BN)
            next_row = _row_number(next_tile, kv_head, PAGE_SIZE, KV_HEADS, BN)
            next_live = next_tile * BN + tl.arange(0, BN) < last if MASKED else None
            _copy_nvfp4_tile(next_key, next_row, next_live, keys, ROWS, BN, CACHE)
            gpu.async_wait_group(1)
        else:
            gpu.async_wait_group(0)
        scores = gpu.set_layout(scores, MMA) * qk_scale[:, None] * kg[None, :]
        vg_ptr = (value + ROWS * 144).to(tl.pointer_type(tl.float16)) + row_mma
        vg = tl.load(vg_ptr, col_live, 0 if MASKED else None).to(tl.float32)
        if MASKED:
            scores = tl.where(tile * BN + col[None, :] < prefix[:, None], scores, -float("inf"))
        next_m = tl.maximum(m, tl.max(scores, 1))
        safe_m = tl.where(next_m == -float("inf"), 0.0, next_m)
        alpha = tl.where(next_m == -float("inf"), 1.0, tl.exp2(m - safe_m))
        diff = scores - safe_m[:, None]
        if PREFILL:
            p = tl.inline_asm_elementwise(
                "ex2.approx.f16x2 $0, $1;", constraints="=r,r", args=[diff.to(tl.float16)],
                dtype=tl.float16, is_pure=True, pack=2,
            ).to(tl.float32)
        else:
            p = tl.exp2(diff)
        denom = denom * alpha + tl.sum(p, 1)
        weighted = p * vg[None, :]
        # Keep the decode numerator in FP16 range even when the prefix grows.
        if PREFILL:
            next_norm = tl.maximum(tl.max(weighted, 1) / 256.0, norm)
        else:
            next_norm = tl.maximum(tl.max(weighted, 1) * tl.maximum(1.0, denom / 32.0), norm)
        inv_norm = _reciprocal(next_norm)
        prev = tl.where(next_norm == norm, alpha, alpha * norm * inv_norm).to(DTYPE)
        factor: tl.constexpr = 1.0 if PREFILL else 4.0
        p_smem.store((weighted * (factor * inv_norm)[:, None]).to(tl.float8e4nv))
        tl.debug_barrier()
        p_in = gpu.set_layout(p_smem.load(), P)
        updated = ()
        for part in tl.static_range(4):
            v = _nvfp4_value_part(val_codes[part].load(), val_scales[part].load(), MMA, BN)
            updated += (tl.dot(p_in, v, acc[part] * prev[:, None], out_dtype=DTYPE),)
        tl.debug_barrier()
        m, norm, acc = next_m, next_norm, updated
    return m, denom, norm, acc


@triton.jit
def _nvfp4_sparse_pages(
    query, cache, pages, layer, kv_head, last, STRIDE: tl.constexpr,
    KV_HEADS: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr, LAYERS: tl.constexpr,
    WHT: tl.constexpr, TOP_PAGES: tl.constexpr, MAX_PAGES: tl.constexpr,
):
    PROBE_TILE: tl.constexpr = 128
    KEEP: tl.constexpr = triton.next_power_of_2(TOP_PAGES - 10)
    local_start = tl.cdiv(last, PAGE_SIZE) - 8
    dim = tl.arange(0, 4) * 65
    if WHT:
        q = tl.load(query + tl.arange(0, 256) * STRIDE).to(tl.float32)
        q = tl.gather(wht16(q[None, :], 1).reshape(256), dim, 0)
    else:
        q = tl.load(query + dim * STRIDE).to(tl.float32)
    top = tl.full((KEEP,), 0, tl.uint32)
    for begin in tl.range(2, local_start, PROBE_TILE, num_stages=1):
        offset = begin + tl.arange(0, PROBE_TILE)
        viable = offset < local_start
        physical = tl.load(pages + offset, viable, 0).to(tl.int64)
        plane = cache + (physical * LAYERS + layer) * (2 * STORAGE_ROWS * KV_HEADS * 256)
        probe = tl.full((PROBE_TILE,), 0.0, tl.float32)
        for sample in tl.static_range(2):
            row = tl.full((PROBE_TILE,), (64 + 128 * sample) * KV_HEADS, tl.int32) + kv_head
            k = load_nvfp4_kv(plane[:, None], row, dim, viable[:, None], PAGE_SIZE * KV_HEADS)
            probe += tl.sum(k * q[None, :], 1)
        # An order-preserving BF16-sized score leaves room for a page tie-break.
        score = probe.to(tl.uint32, bitcast=True)
        ordered = tl.where((score >> 31) != 0, ~score, score ^ 0x80000000)
        key = (ordered & 0xFFFF0000) | (MAX_PAGES - offset).to(tl.uint32)
        candidates = tl.topk(tl.where(viable, key, 0), KEEP)
        top = tl.topk(tl.cat(top, candidates, can_reorder=True), KEEP)
    return _sparse_page_list(top, last, PAGE_SIZE, TOP_PAGES, MAX_PAGES)


@triton.jit(do_not_specialize=["tokens"])
def flash_paged_nvfp4_sm120(
    q_ptr, cache, pages, slots, offsets, lengths, out, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr,
    gate_ptr=None, GATE_STRIDE_T: tl.constexpr = 0, GATE_STRIDE_H: tl.constexpr = 0,
    GATE_STRIDE_D: tl.constexpr = 1, USE_WHT16: tl.constexpr = False,
    SPARSE_TOP_PAGES: tl.constexpr = 0, MAX_PAGES: tl.constexpr = 1024,
):
    tl.static_assert((BM == 32 or BM == 64) and BN == 64 and BM % G == 0 and PAGE_SIZE == 256 and STORAGE_ROWS == 146)
    if SPARSE_TOP_PAGES > 0:
        tl.static_assert(SPARSE_TOP_PAGES >= 11 and SPARSE_TOP_PAGES <= 128 and MAX_PAGES < 65536)
    Q_STEP: tl.constexpr = BM // G
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [BM // 16, 64 // BM], [16, 8])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    task = tl.cdiv(tokens, Q_STEP) * KV_HEADS - 1 - tl.program_id(0)
    if task < 0:
        return
    kv_head = task % KV_HEADS
    first = task // KV_HEADS * Q_STEP
    row = tl.arange(0, BM)
    token = first + row // G
    head = kv_head * G + row % G
    valid = token < tokens
    output_rows = gpu.alloc((BM,), tl.int32)
    output_rows.store(token * (KV_HEADS * G) + head)
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    q_base = q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H
    prefix = gpu.set_layout(base + token + 1, row_layout)
    last = base + tl.minimum(first + Q_STEP, tokens)
    tile_count = tl.cdiv(last, BN)
    use_sparse = last > 32768
    schedule = None
    if SPARSE_TOP_PAGES > 0:
        PAGE_LIST: tl.constexpr = triton.next_power_of_2(SPARSE_TOP_PAGES)
        schedule = gpu.alloc((PAGE_LIST,), tl.int32)
        if use_sparse:
            selected = _nvfp4_sparse_pages(
                q_ptr + first * Q_STRIDE_T + kv_head * G * Q_STRIDE_H, cache, pages, layer, kv_head,
                last, Q_STRIDE_D, KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, USE_WHT16, SPARSE_TOP_PAGES, MAX_PAGES,
            )
            schedule.store(selected)
            tl.debug_barrier()
    q = _nvfp4_query_parts(q_base, valid, Q_STRIDE_D, USE_WHT16, BM)
    q = _stage_nvfp4_query(q, BM)
    m, denom, norm, acc = _fp8_accumulators(BM, MMA, True)
    norm *= 1e-20
    keys = _nvfp4_operand_scratch(BN)
    values = _nvfp4_operand_scratch(BN)
    SHARED: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    p_smem = gpu.alloc((BM, BN), tl.float8e4nv, layout=SHARED)
    if SPARSE_TOP_PAGES > 0 and use_sparse:
        tile_count = (SPARSE_TOP_PAGES - 1) * (PAGE_SIZE // BN) + tl.cdiv((last - 1) % PAGE_SIZE + 1, BN)
        _, denom, norm, acc = _nvfp4_segment(
            cache, pages, layer, kv_head, 0, tile_count, prefix, last, q, m, denom, norm, acc, keys, values, p_smem,
            KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, MMA, STAGES, SCALE_LOG2, 1, True, True,
            schedule, SHARED_QUERY=True,
        )
    else:
        _, denom, norm, acc = _nvfp4_segment(
            cache, pages, layer, kv_head, 0, tile_count, prefix, last, q, m, denom, norm, acc,
            keys, values, p_smem, KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS,
            BM, BN, MMA, STAGES, SCALE_LOG2, 1, True, True, SHARED_QUERY=True,
        )

    inv_l = norm * 8.0 * _reciprocal(tl.where(denom > 0, denom, 1.0))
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
            gate_base = gpu.set_layout(gate_ptr + token * GATE_STRIDE_T + head * GATE_STRIDE_H, row_layout)
            gate = tl.load(gate_base[:, None] + d * GATE_STRIDE_D, valid[:, None], 0.0)
            result = _fp8_attention_gate(result, gate, out.dtype.element_ty)
        tl.store(out_base[:, None] + d * O_STRIDE_D, result, valid[:, None])
