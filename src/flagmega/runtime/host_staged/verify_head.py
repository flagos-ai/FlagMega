# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free runtime adapters binding compiler-owned verification heads."""

from __future__ import annotations

import os
from typing import NamedTuple

import torch

from flagmega.contracts.runtime import load_runtime_host
from flagmega.runtime.backends.triton.precompiled import launch_helper_kernel

_HEAD_SCREEN_CTAS = 216
_HEAD_SCREEN_QUAD_TILE_N = 16
_HEAD_SCREEN_WARPS = 4
_HEAD_SEED_CTAS = 16
_HEAD_TIGHTEN_CTAS = 32
_HEAD_REFINE_CTAS = 8


class _Dp4a3Workspace(NamedTuple):
    codes: torch.Tensor
    stats: torch.Tensor
    threshold: torch.Tensor
    screened_rows: torch.Tensor
    screened_count: torch.Tensor
    upper: torch.Tensor
    final_count: torch.Tensor
    result: torch.Tensor
    screened_upper: torch.Tensor
    block_best_row: torch.Tensor
    seed_best_value: torch.Tensor
    seed_best_row: torch.Tensor
    partial_value: torch.Tensor
    partial_row: torch.Tensor
    partial_count: torch.Tensor


def _load_argmax_pass1():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_argmax_pass1


def _load_argmax_pass2():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_argmax_pass2


def _load_logits_kernel():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_logits_kernel


def _load_dp4a3_kernel(name: str, family: str = "sm120_verify_head_dp4a3"):
    def _loader():
        return getattr(load_runtime_host().triton_helper_family(family), name)

    return _loader


def head_plane_views(packed: torch.Tensor):
    """View a contiguous dp4a_3_3_2 UINT8 weight buffer as its five INT32 planes."""
    if packed.ndim != 2 or packed.dtype != torch.uint8 or packed.shape[1] % 32 or not packed.is_contiguous():
        raise ValueError("expected contiguous UINT8 storage with complete 32-code blocks")
    blocks = packed.numel() // 32
    return packed.view(-1).view(torch.int32).split((2 * blocks, blocks, blocks, 2 * blocks, 2 * blocks))


def _alloc_dp4a3_workspace(hidden: int, vocab: int, device: torch.device, rows: int = 8) -> _Dp4a3Workspace:
    return _Dp4a3Workspace(
        codes=torch.empty((hidden // 1024, 8, rows // 4, 32, 4), dtype=torch.int32, device=device),
        stats=torch.empty((5, hidden // 1024, rows // 4, 32, 4), dtype=torch.float32, device=device),
        threshold=torch.empty(rows, dtype=torch.float32, device=device),
        screened_rows=torch.empty((rows, vocab), dtype=torch.int32, device=device),
        screened_count=torch.empty(rows, dtype=torch.int32, device=device),
        upper=torch.empty((rows, vocab), dtype=torch.float32, device=device),
        final_count=torch.empty(rows, dtype=torch.int32, device=device),
        result=torch.empty(rows, dtype=torch.int32, device=device),
        screened_upper=torch.empty((rows, vocab), dtype=torch.float16, device=device),
        block_best_row=torch.empty((rows, _HEAD_SCREEN_CTAS), dtype=torch.int32, device=device),
        seed_best_value=torch.empty(rows, dtype=torch.float32, device=device),
        seed_best_row=torch.empty(rows, dtype=torch.int32, device=device),
        partial_value=torch.empty((rows, _HEAD_SEED_CTAS), dtype=torch.float32, device=device),
        partial_row=torch.empty((rows, _HEAD_SEED_CTAS), dtype=torch.int32, device=device),
        partial_count=torch.empty((rows, _HEAD_REFINE_CTAS), dtype=torch.int32, device=device),
    )


def _launch_dp4a3_chunk(x, planes, scales, seeds, scratch, out, vocab: int, hidden: int, vector_loads=False):
    tokens = int(x.shape[0])
    seed_count = 0 if seeds is None else int(seeds.shape[1])
    device = x.device
    use_three_bit = tokens == 1
    row_layout = 12 if tokens > 8 else 8
    row_args = (row_layout,) if row_layout > 8 else ()
    launch_helper_kernel(
        "verify_head_dp4a3.prep_x_q8_m8",
        _load_dp4a3_kernel("prep_x_q8_m8"),
        (hidden // 128, -(-tokens // 8)),
        (x, scratch.codes, scratch.stats, scratch.screened_count, hidden, tokens, use_three_bit, *row_args),
        {"num_warps": 8, "enable_fp_fusion": False},
        device=device,
    )
    x_aligned = x.data_ptr() % 16 == 0
    if use_three_bit:
        launch_helper_kernel(
            "verify_head_dp4a3.screen3_dp4a_m1",
            _load_dp4a3_kernel("screen3_dp4a_m1", "sm120_verify_head_screen3"),
            (_HEAD_SCREEN_CTAS,),
            (scratch.codes, scratch.stats, *planes[:2], scales, scratch.screened_upper, scratch.block_best_row,
             vocab, hidden, _HEAD_SCREEN_CTAS, _HEAD_SCREEN_QUAD_TILE_N),
            {"num_warps": _HEAD_SCREEN_WARPS},
            device=device,
        )
    else:
        # These scalar specializations won the zero-spill sweep on SM120.
        screen_warps = 8 if not vector_loads and (tokens == 3 or tokens >= 10) else _HEAD_SCREEN_WARPS
        screen_tile = 32 if vector_loads or tokens == 2 else _HEAD_SCREEN_QUAD_TILE_N
        launch_helper_kernel(
            "verify_head_dp4a3.screen4_dp4a_m8",
            _load_dp4a3_kernel("screen4_dp4a_m8"),
            (_HEAD_SCREEN_CTAS,),
            (
                scratch.codes, scratch.stats, *planes[:3], scales,
                scratch.screened_upper, scratch.block_best_row,
                vocab, hidden, _HEAD_SCREEN_CTAS, screen_tile,
                screen_warps, tokens <= 4, vector_loads, row_layout, tokens,
            ),
            {"num_warps": screen_warps},
            device=device,
        )
    stride = seed_ctas = _HEAD_SEED_CTAS
    launch_helper_kernel(
        "verify_head_dp4a3.preseed_exact_m8",
        _load_dp4a3_kernel("preseed_exact_m8"),
        (seed_ctas, tokens),
        (
            x, *planes, scales, scratch.block_best_row, seeds,
            scratch.partial_value, scratch.partial_row,
            vocab, hidden, _HEAD_SCREEN_CTAS, seed_count, seed_ctas, stride, x_aligned,
        ),
        {"num_warps": 8},
        device=device,
    )
    launch_helper_kernel(
        "verify_head_dp4a3.reduce_head_seed_m8",
        _load_dp4a3_kernel("reduce_head_seed_m8"),
        (tokens,),
        (
            scratch.partial_value, scratch.partial_row, scratch.threshold,
            scratch.seed_best_value, scratch.seed_best_row, seed_ctas, stride,
        ),
        {"num_warps": 1},
        device=device,
    )
    launch_helper_kernel(
        "verify_head_dp4a3.compact_screen4_m8",
        _load_dp4a3_kernel("compact_screen4_m8"),
        (-(-vocab // 1024), tokens),
        (scratch.screened_upper, scratch.threshold, scratch.screened_rows, scratch.screened_count, vocab, 1024),
        {},
        device=device,
    )
    launch_helper_kernel(
        "verify_head_dp4a3.tighten6_from4_dp4a_m8",
        _load_dp4a3_kernel("tighten6_from4_dp4a_m8"),
        (_HEAD_TIGHTEN_CTAS, tokens),
        (
            scratch.codes, scratch.stats, *planes[:4], scales,
            scratch.screened_rows, scratch.screened_count, scratch.upper, scratch.threshold,
            vocab, hidden, _HEAD_TIGHTEN_CTAS, *row_args,
        ),
        {"num_warps": 8},
        device=device,
    )
    launch_helper_kernel(
        "verify_head_dp4a3.exact_refine_argmax_m8",
        _load_dp4a3_kernel("exact_refine_argmax_m8"),
        (_HEAD_REFINE_CTAS, tokens),
        (
            x, *planes, scales, scratch.screened_rows, scratch.screened_count,
            scratch.upper, scratch.threshold, scratch.partial_value, scratch.partial_row,
            scratch.partial_count, vocab, hidden, _HEAD_REFINE_CTAS, stride, x_aligned,
        ),
        {},
        device=device,
    )
    launch_helper_kernel(
        "verify_head_dp4a3.reduce_head_result_m8",
        _load_dp4a3_kernel("reduce_head_result_m8"),
        (tokens,),
        (
            scratch.partial_value, scratch.partial_row, scratch.partial_count,
            scratch.seed_best_value, scratch.seed_best_row,
            scratch.final_count, out, _HEAD_REFINE_CTAS, stride,
        ),
        {"num_warps": 1},
        device=device,
    )


def bind_sm120_dp4a3_verify_head(codes: torch.Tensor, scales: torch.Tensor, *, max_tokens: int = 16):
    """Build CUDA-graph-safe (head_argmax, compute_logits) over SM120 dp4a_3_3_2 bit planes."""
    vocab, hidden = int(codes.shape[0]), int(codes.shape[1])
    if hidden % 1024 != 0:
        raise ValueError(f"SM120 DP4A3 verification head requires hidden % 1024 == 0, got {hidden}.")
    planes = head_plane_views(codes)
    cap_m = max(8, int(max_tokens))
    scratch = _alloc_dp4a3_workspace(hidden, vocab, codes.device, 12 if cap_m > 8 else 8)

    vector_loads = os.environ.get("FLAGMEGA_VERIFY_HEAD_VECTOR_LOADS") == "1"

    def head(hidden_states: torch.Tensor, seeds, output: torch.Tensor) -> None:
        rows = int(hidden_states.shape[0])
        if rows > cap_m:
            raise ValueError(f"Verification head supports at most {cap_m} rows, got {rows}.")
        x = hidden_states if (hidden_states.dtype == torch.float32 and hidden_states.is_contiguous()) else (
            hidden_states.to(torch.float32).contiguous()
        )
        if rows <= (12 if not vector_loads else 8):
            _launch_dp4a3_chunk(x, planes, scales, seeds, scratch, output, vocab, hidden, vector_loads)
            return
        for start in range(0, rows, 8):
            end = min(start + 8, rows)
            s_chunk = None if seeds is None else seeds[start:end]
            _launch_dp4a3_chunk(
                x[start:end], planes, scales, s_chunk, scratch, output[start:end], vocab, hidden, vector_loads,
            )

    def compute_logits(hidden_states: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        rows = int(hidden_states.shape[0])
        direct = out is not None and out.dtype == torch.float32 and out.is_contiguous() and out.numel() == rows * vocab
        buf = out if direct else torch.empty((rows, vocab), dtype=torch.float32, device=codes.device)
        x = hidden_states if (hidden_states.dtype == torch.float32 and hidden_states.is_contiguous()) else (
            hidden_states.to(torch.float32).contiguous()
        )
        for row in range(rows):
            launch_helper_kernel(
                "verify_head_dp4a3.materialize_head_logits",
                _load_dp4a3_kernel("materialize_head_logits"),
                (-(-vocab // 8),),
                (x[row], *planes, scales, buf.view(rows, vocab)[row], vocab, hidden),
                {"num_warps": 8},
                device=codes.device,
            )
        if out is not None and not direct:
            out.copy_(buf.view_as(out))
            return out
        return buf

    return head, compute_logits


def bind_q8_verify_head(codes: torch.Tensor, scales: torch.Tensor, *, max_tokens: int = 16):
    """Build CUDA-graph-safe (head_argmax, compute_logits) callables over group-32 INT8 weights."""
    vocab, hidden = int(codes.shape[0]), int(codes.shape[1])
    if hidden % 64 != 0:
        raise ValueError(f"Q8 verification head requires hidden % 64 == 0, got {hidden}.")
    tile_m, tile_n, tile_k = 16, 64, 64
    tiles_n = -(-vocab // tile_n)
    cap_m = max(tile_m, int(max_tokens))
    partial_max = torch.empty((cap_m, tiles_n), dtype=torch.float32, device=codes.device)
    partial_idx = torch.empty((cap_m, tiles_n), dtype=torch.int32, device=codes.device)

    def head(hidden_states: torch.Tensor, _seeds, output: torch.Tensor) -> None:
        rows = int(hidden_states.shape[0])
        if rows > cap_m:
            raise ValueError(f"Verification head supports at most {cap_m} rows, got {rows}.")
        launch_helper_kernel(
            "q8_verify_head.q8_head_argmax_pass1",
            _load_argmax_pass1,
            (tiles_n,),
            (
                hidden_states, codes, scales, partial_max, partial_idx,
                rows, vocab, hidden, int(hidden_states.stride(0)), tiles_n,
                tile_m, tile_n, tile_k,
            ),
            {"num_warps": 4},
            device=hidden_states.device,
        )
        launch_helper_kernel(
            "q8_verify_head.q8_head_argmax_pass2",
            _load_argmax_pass2,
            (rows,),
            (partial_max, partial_idx, output, tiles_n, 256),
            {"num_warps": 4},
            device=hidden_states.device,
        )

    def compute_logits(hidden_states: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        rows = int(hidden_states.shape[0])
        direct = out is not None and out.dtype == torch.float32 and out.is_contiguous() and out.numel() == rows * vocab
        buf = out if direct else torch.empty((rows, vocab), dtype=torch.float32, device=codes.device)
        tiles_m = -(-rows // tile_m)
        launch_helper_kernel(
            "q8_verify_head.q8_head_logits_kernel",
            _load_logits_kernel,
            (tiles_n, tiles_m),
            (
                hidden_states, codes, scales, buf,
                rows, vocab, hidden, int(hidden_states.stride(0)),
                tile_m, tile_n, tile_k,
            ),
            {"num_warps": 4},
            device=hidden_states.device,
        )
        if out is not None and not direct:
            out.copy_(buf.view_as(out))
            return out
        return buf

    return head, compute_logits


__all__ = ["bind_q8_verify_head", "bind_sm120_dp4a3_verify_head", "head_plane_views"]
