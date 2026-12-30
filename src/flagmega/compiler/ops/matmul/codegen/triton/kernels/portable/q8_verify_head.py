# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Portable Triton Q8-MMA verification head and two-pass greedy argmax kernels."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def q8_head_argmax_pass1(
    hidden_ptr,
    codes_ptr,
    scales_ptr,
    partial_max_ptr,
    partial_idx_ptr,
    rows,
    vocab: tl.constexpr,
    hidden_dim: tl.constexpr,
    h_stride: tl.constexpr,
    tiles_n: tl.constexpr,
    tile_m: tl.constexpr,
    tile_n: tl.constexpr,
    tile_k: tl.constexpr,
):
    pn = tl.program_id(0)
    m_idx = tl.arange(0, tile_m)
    n_idx = pn * tile_n + tl.arange(0, tile_n)
    m_mask = m_idx < rows
    n_mask = n_idx < vocab
    k_idx = tl.arange(0, tile_k)
    g_idx = tl.arange(0, tile_k // 32)
    acc = tl.zeros((tile_m, tile_n), tl.float32)
    a_base = hidden_ptr + m_idx[:, None].to(tl.int64) * h_stride
    b_base = codes_ptr + n_idx[:, None].to(tl.int64) * hidden_dim
    s_base = scales_ptr + n_idx[:, None].to(tl.int64) * (hidden_dim // 32)
    for start in tl.range(0, hidden_dim, tile_k, num_stages=2):
        k = start + k_idx
        g = (start // 32) + g_idx
        a = tl.load(a_base + k[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
        q = tl.load(b_base + k[None, :], n_mask[:, None], other=0).to(tl.int8, bitcast=True).to(tl.float32)
        s = tl.load(s_base + g[None, :], n_mask[:, None], other=0.0).to(tl.float32)
        s_exp = tl.reshape(tl.broadcast_to(s[:, :, None], (tile_n, tile_k // 32, 32)), (tile_n, tile_k))
        w = tl.trans((q * s_exp).to(tl.bfloat16))
        acc = tl.dot(a, w, acc=acc)
    masked = tl.where(n_mask[None, :], acc, -float("inf"))
    best_val = tl.max(masked, axis=1)
    is_best = (masked == best_val[:, None]) & n_mask[None, :]
    best_idx = tl.min(tl.where(is_best, n_idx[None, :], vocab), axis=1)
    out_off = m_idx.to(tl.int64) * tiles_n + pn
    tl.store(partial_max_ptr + out_off, best_val, mask=m_mask)
    tl.store(partial_idx_ptr + out_off, best_idx.to(tl.int32), mask=m_mask)


@triton.jit
def q8_head_argmax_pass2(
    partial_max_ptr,
    partial_idx_ptr,
    output_ptr,
    tiles_n: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    best_val = -float("inf")
    best_idx = 2147483647
    offs = tl.arange(0, block)
    base = row.to(tl.int64) * tiles_n
    for start in tl.range(0, tiles_n, block):
        pos = start + offs
        valid = pos < tiles_n
        vals = tl.load(partial_max_ptr + base + pos, mask=valid, other=-float("inf"))
        idxs = tl.load(partial_idx_ptr + base + pos, mask=valid, other=2147483647)
        chunk_max = tl.max(vals, axis=0)
        chunk_idx = tl.min(tl.where(valid & (vals == chunk_max), idxs, 2147483647), axis=0)
        better = (chunk_max > best_val) | ((chunk_max == best_val) & (chunk_idx < best_idx))
        best_val = tl.where(better, chunk_max, best_val)
        best_idx = tl.where(better, chunk_idx, best_idx)
    tl.store(output_ptr + row, best_idx.to(tl.int32))


@triton.jit
def q8_head_logits_kernel(
    hidden_ptr,
    codes_ptr,
    scales_ptr,
    logits_ptr,
    rows,
    vocab: tl.constexpr,
    hidden_dim: tl.constexpr,
    h_stride: tl.constexpr,
    tile_m: tl.constexpr,
    tile_n: tl.constexpr,
    tile_k: tl.constexpr,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    m_idx = pm * tile_m + tl.arange(0, tile_m)
    n_idx = pn * tile_n + tl.arange(0, tile_n)
    m_mask = m_idx < rows
    n_mask = n_idx < vocab
    k_idx = tl.arange(0, tile_k)
    g_idx = tl.arange(0, tile_k // 32)
    acc = tl.zeros((tile_m, tile_n), tl.float32)
    a_base = hidden_ptr + m_idx[:, None].to(tl.int64) * h_stride
    b_base = codes_ptr + n_idx[:, None].to(tl.int64) * hidden_dim
    s_base = scales_ptr + n_idx[:, None].to(tl.int64) * (hidden_dim // 32)
    for start in tl.range(0, hidden_dim, tile_k, num_stages=2):
        k = start + k_idx
        g = (start // 32) + g_idx
        a = tl.load(a_base + k[None, :], m_mask[:, None], other=0.0).to(tl.bfloat16)
        q = tl.load(b_base + k[None, :], n_mask[:, None], other=0).to(tl.int8, bitcast=True).to(tl.float32)
        s = tl.load(s_base + g[None, :], n_mask[:, None], other=0.0).to(tl.float32)
        s_exp = tl.reshape(tl.broadcast_to(s[:, :, None], (tile_n, tile_k // 32, 32)), (tile_n, tile_k))
        w = tl.trans((q * s_exp).to(tl.bfloat16))
        acc = tl.dot(a, w, acc=acc)
    out_off = m_idx[:, None].to(tl.int64) * vocab + n_idx[None, :]
    tl.store(logits_ptr + out_off, acc, mask=m_mask[:, None] & n_mask[None, :])
