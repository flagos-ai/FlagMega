# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Width-invariant split-K decode over group-16 NVFP4 paged KV."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu

from .flash_paged_fp8 import _fp8_accumulators, _fp8_attention_gate
from .flash_paged_nvfp4 import _nvfp4_operand_scratch, _nvfp4_query_parts, _nvfp4_segment, _stage_nvfp4_query
from .gqa_decode_int8 import _gqa_decode_packed_values, _store_packed_partial


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_nvfp4_split_k(
    q_ptr, cache, pages, slots, offsets, lengths, partial_m, partial_l, partial_acc, tokens, layer,
    Q_STRIDE_T: tl.constexpr, Q_STRIDE_H: tl.constexpr, Q_STRIDE_D: tl.constexpr,
    KV_HEADS: tl.constexpr, G: tl.constexpr, PAGE_SIZE: tl.constexpr, STORAGE_ROWS: tl.constexpr,
    LAYERS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, STAGES: tl.constexpr, SPLITS: tl.constexpr,
    SCALE_LOG2: tl.constexpr, IS_RAGGED: tl.constexpr, USE_WHT16: tl.constexpr = False,
):
    tl.static_assert((BM == 32 or BM == 64) and BN == 64 and G == 8 and SPLITS == 36)
    tl.static_assert(PAGE_SIZE == 256 and STORAGE_ROWS == 146)
    Q_STEP: tl.constexpr = BM // G
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [BM // 16, 64 // BM], [16, 8])
    task = tl.program_id(0)
    kv_head = task % KV_HEADS
    split = task // KV_HEADS % SPLITS
    first = task // (KV_HEADS * SPLITS) * Q_STEP
    if first >= tokens:
        return
    base = tl.load(lengths) - tl.load(offsets + 1) if IS_RAGGED else tl.load(slots).to(tl.int32)
    last = base + tl.minimum(first + Q_STEP, tokens)
    row = tl.arange(0, BM)
    token = first + row // G
    head = kv_head * G + row % G
    valid = token < tokens
    ml = ((split * tokens + token) * (KV_HEADS * G) + head).to(tl.int64)
    prefix = gpu.set_layout(base + token + 1, gpu.SlicedEncoding(1, MMA))
    m, denom, norm, acc = _fp8_accumulators(BM, MMA)
    norm *= 1e-20
    q = _nvfp4_query_parts(q_ptr + token * Q_STRIDE_T + head * Q_STRIDE_H, valid, Q_STRIDE_D, USE_WHT16, BM)
    if USE_WHT16:
        q = _stage_nvfp4_query(q, BM)
    keys = _nvfp4_operand_scratch(BN)
    values = _nvfp4_operand_scratch(BN)
    SHARED: tl.constexpr = gpu.swizzled_shared_layout(16, 2, 4, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    p_smem = gpu.alloc((BM, BN), tl.float8e4nv, layout=SHARED)
    # Split assignment and masking depend on absolute tile indices.
    m, denom, norm, acc = _nvfp4_segment(
        cache, pages, layer, kv_head, split, tl.cdiv(last, BN), prefix, last, q, m, denom, norm, acc,
        keys, values, p_smem, KV_HEADS, PAGE_SIZE, STORAGE_ROWS, LAYERS, BM, BN, MMA, STAGES,
        SCALE_LOG2, SPLITS, True, False, SHARED_QUERY=USE_WHT16,
    )
    scale = norm[:, None] * 2.0
    a0, a1, a2, a3 = acc
    scaled = (a0.to(tl.float32) * scale, a1.to(tl.float32) * scale,
              a2.to(tl.float32) * scale, a3.to(tl.float32) * scale)
    _store_packed_partial(partial_m, partial_l, partial_acc, ml, valid, m, denom, scaled, MMA)


@triton.jit(do_not_specialize=["tokens"])
def gqa_decode_nvfp4_reduce(
    partial_m, partial_l, partial_acc, out, tokens,
    O_STRIDE_T: tl.constexpr, O_STRIDE_H: tl.constexpr, O_STRIDE_D: tl.constexpr,
    Q_HEADS: tl.constexpr, SPLITS: tl.constexpr,
    gate_ptr=None, GATE_STRIDE_T: tl.constexpr = 0, GATE_STRIDE_H: tl.constexpr = 0,
    GATE_STRIDE_D: tl.constexpr = 1,
):
    task = tl.program_id(0)
    token = task // (Q_HEADS * 8)
    if token >= tokens:
        return
    head = task // 8 % Q_HEADS
    col = (task % 8) * 32 + tl.arange(0, 32)
    values = _gqa_decode_packed_values(partial_m, partial_l, partial_acc, tokens, token, head, col, Q_HEADS, SPLITS)
    if gate_ptr is not None:
        gate = tl.load(gate_ptr + token * GATE_STRIDE_T + head * GATE_STRIDE_H + col * GATE_STRIDE_D)
        values = _fp8_attention_gate(values, gate, out.dtype.element_ty)
    tl.store(out + token * O_STRIDE_T + head * O_STRIDE_H + col * O_STRIDE_D, values)
