# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Split-K BF16 GQA for a bounded ring prefix and a non-causal self block."""

import triton
import triton.language as tl
from triton.experimental.tle.language import gpu


@triton.jit
def _copy_tile(base, rows, live, tile, part: tl.constexpr):
    layout: tl.constexpr = gpu.BlockEncoding([1, 8], [4, 8], [4, 1], [1, 0])
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, layout)
    row = gpu.set_layout(rows, row_layout)
    valid = gpu.set_layout(live, row_layout)
    d = gpu.set_layout(tl.arange(0, 64), gpu.SlicedEncoding(0, layout))
    ptr = tl.multiple_of(base, 16) + row[:, None] + part * 64 + d[None, :]
    gpu.copy(ptr, tile, [64, 64], mask=valid[:, None], is_async=True, cache_modifier=".ca")


@triton.jit
def flash_sdpa_prefix_split_k_sm120(
    Q, K, V, PrefixK, PrefixV, Bounds, PartialM, PartialL, PartialAcc,
    Q_TOKENS: tl.constexpr, KV_TOKENS: tl.constexpr, Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr, PREFIX_CAP: tl.constexpr, SPLITS: tl.constexpr,
    SCALE: tl.constexpr,
):
    G: tl.constexpr = Q_HEADS // KV_HEADS
    tl.static_assert(Q_TOKENS * G <= 64 and KV_TOKENS > 0 and KV_TOKENS <= 64)
    MMA: tl.constexpr = gpu.MmaEncoding([2, 0], [4, 1], [16, 8])
    SHARED: tl.constexpr = gpu.swizzled_shared_layout(8, 4, 2, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    SHARED_F32: tl.constexpr = gpu.swizzled_shared_layout(4, 4, 2, [1, 0], 1, [1, 1], [1, 1], [1, 0])
    split = tl.program_id(0) // KV_HEADS
    head = tl.program_id(0) % KV_HEADS
    start = tl.load(Bounds)
    length = tl.maximum(tl.load(Bounds + 1) - start, 0)
    tiles = tl.cdiv(length, 64)
    if split >= tiles and split != 0:
        return

    row = tl.arange(0, 64)
    q_init_index = row // G * Q_HEADS + head * G + row % G
    q_init_live = row < Q_TOKENS * G
    dot_a: tl.constexpr = gpu.DotOperandEncoding(0, MMA, 2)
    q0 = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    q1 = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    q2 = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    q3 = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    _copy_tile(Q, q_init_index * 256, q_init_live, q0, 0)
    _copy_tile(Q, q_init_index * 256, q_init_live, q1, 1)
    _copy_tile(Q, q_init_index * 256, q_init_live, q2, 2)
    _copy_tile(Q, q_init_index * 256, q_init_live, q3, 3)
    gpu.async_commit_group()
    gpu.async_wait_group(0)
    tl.debug_barrier()
    scratch = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    p_smem = gpu.alloc((64, 64), tl.bfloat16, layout=SHARED)
    row_layout: tl.constexpr = gpu.SlicedEncoding(1, MMA)
    col_layout: tl.constexpr = gpu.SlicedEncoding(0, MMA)
    m = gpu.set_layout(tl.full((64,), -float("inf"), tl.float32), row_layout)
    denom = gpu.set_layout(tl.zeros((64,), tl.float32), row_layout)
    zero = gpu.set_layout(tl.zeros((64, 64), tl.float32), MMA)
    acc0 = zero
    acc1 = zero
    acc2 = zero
    acc3_smem = gpu.alloc((64, 64), tl.float32, layout=SHARED_F32)
    acc3_smem.store(zero)
    tl.debug_barrier()

    # Split zero also owns the self block, including when the prefix is empty.
    prefix_count = tl.maximum(0, tl.cdiv(tiles - split, SPLITS))
    for i in tl.range(prefix_count + (split == 0), num_stages=1):
        col = tl.arange(0, 64)
        self_block = i == prefix_count
        pos = (split + i * SPLITS) * 64 + col
        slot = tl.where(self_block, col, (start + pos) % PREFIX_CAP)
        live = tl.where(self_block, col < KV_TOKENS, pos < length)
        kv_offset = (slot * KV_HEADS + head) * 256
        key = tl.where(self_block, K, PrefixK)
        value = tl.where(self_block, V, PrefixV)

        scores = zero
        for part in tl.static_range(4):
            q_tile = q0 if part == 0 else (q1 if part == 1 else (q2 if part == 2 else q3))
            _copy_tile(key, kv_offset, live, scratch, part)
            gpu.async_commit_group()
            gpu.async_wait_group(0)
            tl.debug_barrier()
            scores = tl.dot(gpu.set_layout(q_tile.load(), dot_a), tl.trans(scratch.load()), scores)
            tl.debug_barrier()
        scores *= SCALE * 1.4426950408889634
        scores = tl.where(gpu.set_layout(live, col_layout)[None, :], scores, -float("inf"))
        next_m = tl.maximum(m, tl.max(scores, 1))
        alpha = tl.exp2(m - next_m)
        p = tl.exp2(scores - next_m[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        m = next_m
        p_smem.store(p.to(tl.bfloat16))
        tl.debug_barrier()
        p_dot = gpu.set_layout(p_smem.load(), dot_a)
        _copy_tile(value, kv_offset, live, scratch, 0)
        gpu.async_commit_group()
        gpu.async_wait_group(0)
        tl.debug_barrier()
        acc0 = tl.dot(p_dot, scratch.load(), acc0 * alpha[:, None])
        tl.debug_barrier()
        _copy_tile(value, kv_offset, live, scratch, 1)
        gpu.async_commit_group()
        gpu.async_wait_group(0)
        tl.debug_barrier()
        acc1 = tl.dot(p_dot, scratch.load(), acc1 * alpha[:, None])
        tl.debug_barrier()
        _copy_tile(value, kv_offset, live, scratch, 2)
        gpu.async_commit_group()
        gpu.async_wait_group(0)
        tl.debug_barrier()
        acc2 = tl.dot(p_dot, scratch.load(), acc2 * alpha[:, None])
        tl.debug_barrier()
        _copy_tile(value, kv_offset, live, scratch, 3)
        gpu.async_commit_group()
        gpu.async_wait_group(0)
        tl.debug_barrier()
        acc3_prior = gpu.set_layout(acc3_smem.load(), MMA)
        acc3_smem.store(tl.dot(p_dot, scratch.load(), acc3_prior * alpha[:, None]))
        tl.debug_barrier()

    out_row = gpu.set_layout(tl.arange(0, 64), row_layout)
    ml = split * Q_TOKENS * Q_HEADS + (out_row // G * Q_HEADS + head * G + out_row % G)
    active = out_row < Q_TOKENS * G
    d = gpu.set_layout(tl.arange(0, 64), col_layout)
    tl.store(PartialM + ml, m, active)
    tl.store(PartialL + ml, denom, active)
    tl.store(PartialAcc + ml[:, None] * 256 + 0 + d[None, :], acc0, active[:, None])
    tl.store(PartialAcc + ml[:, None] * 256 + 64 + d[None, :], acc1, active[:, None])
    tl.store(PartialAcc + ml[:, None] * 256 + 128 + d[None, :], acc2, active[:, None])
    tl.store(PartialAcc + ml[:, None] * 256 + 192 + d[None, :], gpu.set_layout(acc3_smem.load(), MMA), active[:, None])


@triton.jit
def flash_sdpa_prefix_reduce_sm120(
    Bounds, PartialM, PartialL, PartialAcc, Out, ROWS: tl.constexpr, SPLITS: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, 256)
    length = tl.maximum(tl.load(Bounds + 1) - tl.load(Bounds), 0)
    active_splits = tl.minimum(SPLITS, tl.maximum(1, tl.cdiv(length, 64)))
    m = -float("inf")
    denom = 0.0
    acc = tl.zeros((256,), tl.float32)
    for split in range(active_splits):
        idx = split * ROWS + row
        local_m = tl.load(PartialM + idx)
        next_m = tl.maximum(m, local_m)
        alpha = tl.exp2(m - next_m)
        beta = tl.exp2(local_m - next_m)
        denom = denom * alpha + tl.load(PartialL + idx) * beta
        acc = acc * alpha + tl.load(PartialAcc + idx * 256 + d) * beta
        m = next_m
    tl.store(Out + row * 256 + d, acc / denom)
