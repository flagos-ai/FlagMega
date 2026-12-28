# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free runtime adapter binding the compiler-owned Q8-MMA verification head."""

from __future__ import annotations

import torch

from flagmega.contracts.runtime import load_runtime_host
from flagmega.runtime.backends.triton.precompiled import launch_helper_kernel


def _load_argmax_pass1():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_argmax_pass1


def _load_argmax_pass2():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_argmax_pass2


def _load_logits_kernel():
    return load_runtime_host().triton_helper_family("q8_verify_head").q8_head_logits_kernel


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
        buf = out if direct else torch.empty((rows, vocab), dtype=torch.float32, device=hidden_states.device)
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


__all__ = ["bind_q8_verify_head"]
