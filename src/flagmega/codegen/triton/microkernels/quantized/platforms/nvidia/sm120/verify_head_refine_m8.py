# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton verify head refine m8."""

from typing import TYPE_CHECKING, NamedTuple

import triton as tr
import triton.language as tl
from triton.experimental.tle.language import gpu

from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.int8_head import _argmax_pair
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_head_screen_m8 import (
    _head_load6,
    compact_screen4_m8,
    prep_x_q8_m8,
    screen4_dp4a_m8,
    tighten6_from4_dp4a_m8,
)
from flagmega.codegen.triton.microkernels.quantized.platforms.nvidia.sm120.verify_q8_m8 import (
    _load4_f32,
    require_spill_free,
)

if TYPE_CHECKING:
    import torch


@tr.jit
def _exact_head_dot(x, hi2, b5, b4, mid2, lo2, weight_scales, row, valid,
                    K: tl.constexpr, LAYOUT: tl.constexpr, X_ALIGNED: tl.constexpr):
    lane = gpu.set_layout(tl.arange(0, 32), gpu.SlicedEncoding(0, LAYOUT))
    acc = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
    for half in tl.static_range(K // 1024):
        block = lane + half * 32
        off = row[:, None] * (K // 32) + block[None, :]
        scale = tl.load(weight_scales + off, valid[:, None], 0.0).to(tl.float32)
        words = _head_load6(hi2, b5, b4, mid2, off, valid[:, None])
        low = tl.load(lo2.to(tl.pointer_type(tl.uint64)) + off, valid[:, None], 0)
        low0, low1 = low.to(tl.uint32), (low >> 32).to(tl.uint32)
        dot = gpu.set_layout(tl.zeros((row.shape[0], 32), tl.float32), LAYOUT)
        for g in tl.static_range(8):
            low = low0 if g < 4 else low1
            word = words[g] | ((low >> ((g % 4) * 2)) & 0x03030303)
            if X_ALIGNED:
                values = _load4_f32(x + block * 32 + g * 4)
            else:
                values = ()
                for byte in tl.static_range(4):
                    values += (tl.load(x + block * 32 + g * 4 + byte),)
            for byte in tl.static_range(4):
                w = (word >> (byte * 8)).to(tl.int8).to(tl.float32)
                dot = tl.fma(w, values[byte][None, :], dot)
        acc = tl.fma(scale, dot, acc)
    return tl.sum(acc, 1)


@tr.jit
def preseed_exact_m8(x, hi2, b5, b4, mid2, lo2, weight_scales, block_best_row, seeds,
                     partial_value, partial_row, N: tl.constexpr, K: tl.constexpr,
                     BLOCKS: tl.constexpr, SEEDS: tl.constexpr, CTAS: tl.constexpr,
                     STRIDE: tl.constexpr, X_ALIGNED: tl.constexpr):
    """Evaluate the coarse block winners and any in-range caller seeds."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    best_value = -float("inf")
    best_row = N
    for step in range(tl.cdiv(BLOCKS + SEEDS, CTAS * 8)):
        pos = (step * CTAS + cta) * 8 + iota
        row = tl.load(block_best_row + token * BLOCKS + pos, pos < BLOCKS, N)
        if SEEDS > 0:
            seed = tl.load(seeds + token * SEEDS + pos - BLOCKS, (pos >= BLOCKS) & (pos < BLOCKS + SEEDS), N)
            row = tl.where(pos < BLOCKS, row, seed)
        valid = (row >= 0) & (row < N)
        if tl.sum(valid.to(tl.int32), 0) > 0:
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, valid, K, layout, X_ALIGNED,
            )
            finite = valid & (tl.abs(score) < float("inf"))
            value, index = tl.reduce(
                (tl.where(finite, score, -float("inf")), tl.where(finite, row, N)), 0, _argmax_pair,
            )
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    tl.store(partial_value + token * STRIDE + cta, best_value)
    tl.store(partial_row + token * STRIDE + cta, best_row)


@tr.jit
def reduce_head_seed_m8(partial_value, partial_row, threshold, seed_best_value, seed_best_row,
                        CTAS: tl.constexpr, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    tl.store(threshold + token, value)
    tl.store(seed_best_value + token, value)
    tl.store(seed_best_row + token, row)


@tr.jit
def exact_refine_argmax_m8(x, hi2, b5, b4, mid2, lo2, weight_scales,
                          candidates, count, upper, threshold, partial_value, partial_row, partial_count,
                          N: tl.constexpr, K: tl.constexpr, CTAS: tl.constexpr, STRIDE: tl.constexpr,
                          X_ALIGNED: tl.constexpr):
    """Filter and score the surviving rows, sharing large lists across CTAs."""
    token = tl.program_id(1)
    cta = tl.program_id(0)
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [4, 1], [1, 0])
    iota = gpu.set_layout(tl.arange(0, 4), gpu.SlicedEncoding(1, layout))
    total = tl.load(count + token)
    cutoff = tl.load(threshold + token)
    best_value = -float("inf")
    best_row = N
    survivors = 0
    scan_tile: tl.constexpr = 32
    scan_lane = tl.arange(0, scan_tile)
    for batch in range(cta * scan_tile, total, CTAS * scan_tile):
        scan_pos = batch + scan_lane
        scan_bound = tl.load(upper + token * N + scan_pos, scan_pos < total, -float("inf"))
        scan_keep = (scan_pos < total) & ((scan_bound >= cutoff) | ~(tl.abs(scan_bound) < float("inf")))
        bitmap = tl.sum(tl.where(scan_keep, 1 << scan_lane, 0).to(tl.uint32), 0)
        kept = tl.sum(scan_keep.to(tl.int32), 0)
        survivors += kept
        for start in range(0, kept, 4):
            rank = start + iota
            # The one-based rank selects a set bit from the tile's survivor mask.
            offset = tl.inline_asm_elementwise(
                "fns.b32 $0, $1, 0, $2;", "=r,r,r", [bitmap, rank + 1], dtype=tl.int32, is_pure=True, pack=1,
            )
            active = rank < kept
            row = tl.load(candidates + token * N + batch + offset, active, N)
            score = _exact_head_dot(
                x + token * K, hi2, b5, b4, mid2, lo2, weight_scales, row, active, K, layout, X_ALIGNED,
            )
            value, index = tl.reduce((tl.where(active, score, -float("inf")), row), 0, _argmax_pair)
            best_value, best_row = _argmax_pair(best_value, best_row, value, index)
    pos = token * STRIDE + cta
    tl.store(partial_value + pos, best_value)
    tl.store(partial_row + pos, best_row)
    tl.store(partial_count + token * CTAS + cta, survivors)


@tr.jit
def reduce_head_result_m8(partial_value, partial_row, partial_count, seed_best_value, seed_best_row,
                          final_count, result, CTAS: tl.constexpr, STRIDE: tl.constexpr):
    token = tl.program_id(0)
    pos = token * STRIDE + tl.arange(0, CTAS)
    value, row = tl.reduce((tl.load(partial_value + pos), tl.load(partial_row + pos)), 0, _argmax_pair)
    _, row = _argmax_pair(tl.load(seed_best_value + token), tl.load(seed_best_row + token), value, row)
    tl.store(result + token, row)
    tl.store(final_count + token, tl.sum(tl.load(partial_count + token * CTAS + tl.arange(0, CTAS)), 0))


_HEAD_SCREEN_CTAS = 216


_HEAD_SCREEN_TILE_N = 8


_HEAD_SCREEN_QUAD_TILE_N = 16


_HEAD_SCREEN_WARPS = 4


_HEAD_SCREEN_PREFETCH = False


_HEAD_SEED_CTAS = 16


_HEAD_TIGHTEN_CTAS = 32


_HEAD_REFINE_CTAS = 8


class HeadM8Workspace(NamedTuple):
    codes: "torch.Tensor"
    stats: "torch.Tensor"
    threshold: "torch.Tensor"
    screened_rows: "torch.Tensor"
    screened_count: "torch.Tensor"
    upper: "torch.Tensor"
    final_count: "torch.Tensor"
    result: "torch.Tensor"
    screened_upper: "torch.Tensor"
    block_best_row: "torch.Tensor"
    seed_best_value: "torch.Tensor"
    seed_best_row: "torch.Tensor"
    partial_value: "torch.Tensor"
    partial_row: "torch.Tensor"
    partial_count: "torch.Tensor"


def head_m8_workspace(x, n):
    """Allocate graph-capture-safe scratch, with room for every candidate on ties."""
    import torch

    k = x.shape[1]
    return HeadM8Workspace(
        codes=torch.empty((k // 1024, 8, 2, 32, 4), dtype=torch.int32, device=x.device),
        stats=torch.empty((5, k // 1024, 2, 32, 4), dtype=torch.float32, device=x.device),
        threshold=torch.empty(8, dtype=torch.float32, device=x.device),
        screened_rows=torch.empty((8, n), dtype=torch.int32, device=x.device),
        screened_count=torch.empty(8, dtype=torch.int32, device=x.device),
        upper=torch.empty((8, n), dtype=torch.float32, device=x.device),
        final_count=torch.empty(8, dtype=torch.int32, device=x.device),
        result=torch.empty(8, dtype=torch.int32, device=x.device),
        screened_upper=torch.empty((8, n), dtype=torch.float16, device=x.device),
        block_best_row=torch.empty((8, _HEAD_SCREEN_CTAS), dtype=torch.int32, device=x.device),
        seed_best_value=torch.empty(8, dtype=torch.float32, device=x.device),
        seed_best_row=torch.empty(8, dtype=torch.int32, device=x.device),
        partial_value=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.float32, device=x.device),
        partial_row=torch.empty((8, _HEAD_SEED_CTAS), dtype=torch.int32, device=x.device),
        partial_count=torch.empty((8, _HEAD_REFINE_CTAS), dtype=torch.int32, device=x.device),
    )


def launch_screened_head_m8(x, planes, weight_scales, seeds, scratch, *, result_out=None, check_spills=False):
    """Run the lossless head with nonnegative packed scales and FP32 activations.

    Exact scores from coarse block winners establish a cutoff for each token.
    The per-token seed list can be empty or padded with -1. All tensors, including
    scratch and the packed weight, must remain live until the stream completes.
    """
    n, groups = weight_scales.shape
    k = groups * 32
    seed_count = 0 if seeds is None else seeds.shape[1]
    tokens = x.shape[0]
    if x.shape != (tokens, k) or not 1 <= tokens <= 8 or k % 1024 or not 0 <= seed_count <= 256:
        raise ValueError("expected x[T, K] for 1–8 tokens and K divisible by 1024, with up to 256 seeds per row")
    if seeds is not None and seeds.shape[0] != tokens:
        raise ValueError("expected one seed list per active token")
    prep = prep_x_q8_m8[(k // 128,)](
        x, scratch.codes, scratch.stats, scratch.screened_count, k, tokens, num_warps=8, enable_fp_fusion=False,
    )
    prefetch = _HEAD_SCREEN_PREFETCH and all(t.data_ptr() % 16 == 0 for t in (*planes[:3], weight_scales))
    x_aligned = x.data_ptr() % 16 == 0
    quad_only = tokens <= 4
    screen_tile = _HEAD_SCREEN_QUAD_TILE_N if quad_only else _HEAD_SCREEN_TILE_N
    screen = screen4_dp4a_m8[(_HEAD_SCREEN_CTAS,)](
        scratch.codes, scratch.stats, *planes[:3], weight_scales, scratch.screened_upper, scratch.block_best_row,
        n, k, _HEAD_SCREEN_CTAS, screen_tile, prefetch,
        WARPS=_HEAD_SCREEN_WARPS, QUAD_ONLY=quad_only, num_warps=_HEAD_SCREEN_WARPS,
    )
    stride = seed_ctas = _HEAD_SEED_CTAS
    seed = preseed_exact_m8[(seed_ctas, tokens)](
        x, *planes, weight_scales, scratch.block_best_row, seeds, scratch.partial_value, scratch.partial_row,
        n, k, _HEAD_SCREEN_CTAS, seed_count, seed_ctas, stride, x_aligned, num_warps=8,
    )
    seed_best = reduce_head_seed_m8[(tokens,)](
        scratch.partial_value, scratch.partial_row, scratch.threshold, scratch.seed_best_value, scratch.seed_best_row,
        seed_ctas, stride, num_warps=1,
    )
    compact = compact_screen4_m8[(tr.cdiv(n, 1024), tokens)](
        scratch.screened_upper, scratch.threshold, scratch.screened_rows, scratch.screened_count, n, 1024,
    )
    tighten = tighten6_from4_dp4a_m8[(_HEAD_TIGHTEN_CTAS, tokens)](
        scratch.codes, scratch.stats, *planes[:4], weight_scales,
        scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
        n, k, _HEAD_TIGHTEN_CTAS, num_warps=8,
    )
    refine = exact_refine_argmax_m8[(_HEAD_REFINE_CTAS, tokens)](
        x, *planes, weight_scales, scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
        scratch.partial_value, scratch.partial_row, scratch.partial_count, n, k, _HEAD_REFINE_CTAS, stride, x_aligned,
    )
    result = scratch.result if result_out is None else result_out
    finalize = reduce_head_result_m8[(tokens,)](
        scratch.partial_value, scratch.partial_row, scratch.partial_count,
        scratch.seed_best_value, scratch.seed_best_row,
        scratch.final_count, result, _HEAD_REFINE_CTAS, stride, num_warps=1,
    )
    if check_spills:
        require_spill_free(prep, screen, seed, seed_best, compact, tighten, refine, finalize)
    return result


@tr.jit
def _materialize_head_logits(x, hi2, b5, b4, mid2, lo2, scales, out, N: tl.constexpr, K: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 1], [1, 32], [8, 1], [1, 0])
    row = tl.program_id(0) * 8 + gpu.set_layout(tl.arange(0, 8), gpu.SlicedEncoding(1, layout))
    valid = row < N
    score = _exact_head_dot(x, hi2, b5, b4, mid2, lo2, scales, row, valid, K, layout, True)
    tl.store(out + row, score, valid)


def materialize_verify_logits(x, planes, scales, out):
    """Evaluate one row with the same exact dot product used by the screened head."""
    n, groups = scales.shape
    _materialize_head_logits[(tr.cdiv(n, 8),)](x, *planes, scales, out, n, groups * 32, num_warps=8)
