# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Triton-free runtime helpers for transactional speculative verify state."""

from __future__ import annotations

from math import prod

import torch

from flagmega.contracts.runtime import load_runtime_host
from flagmega.ir.schemas.states.speculative_verify import (
    INDEX_TRACE_LAYOUT,
    VERIFY_TRACE_LAYOUT,
    verify_trace_layout,
)
from flagmega.runtime.backends.triton.precompiled import launch_helper_kernel


class VerifyTraceArena:
    """One reusable allocation for the raw conv inputs and rank-one updates."""

    layout = {name: (shape, getattr(torch, dtype)) for name, (shape, dtype) in VERIFY_TRACE_LAYOUT.items()}

    def __init__(
        self, device=None, *, storage=None, ple_output=False, tokens=8, ple_ring=False,
        has_index: bool = True, has_ple: bool = True,
    ):
        offset = 0
        slices = {}
        self.tokens = tokens
        self.ple_ring = ple_ring
        self.has_index = has_index
        self.has_ple = has_ple
        self.ple_output = None
        layout = verify_trace_layout(VERIFY_TRACE_LAYOUT, tokens)
        for name, (shape, dtype_name) in layout.items():
            if (not has_index and name in INDEX_TRACE_LAYOUT) or (not has_ple and name == "ple_trace"):
                setattr(self, name, None)
                continue
            dtype = getattr(torch, dtype_name)
            if name == "ple_trace" and ple_output:
                shape = (9 if ple_ring else max(9, tokens), 8192)
            offset = ((offset + 255) // 256) * 256
            size = prod(shape) * dtype.itemsize
            slices[name] = (offset, size, shape, dtype)
            offset += size
            if name == "gdn_trace_decay":
                # The pending counts occupy a private plane after the ABI-visible
                # decays. Match their layer stride so a compiled call receiving
                # a layer slice can access its own marker with the same offset.
                slices["gdn_pending_keep"] = (offset, size, shape, dtype)
                offset += size
                # Words 6 and 7 hold the pending accepted path, independent of the active tree.
                slices["tree_meta"] = (offset, 32, (8,), torch.int32)
                offset += 32
        # Source and decay pointers are passed to packaged kernels as layer
        # slices. The arena alignment lets both recover the same metadata address.
        alignment = 1 << (slices["gdn_conv_qkv"][1] - 1).bit_length()
        if storage is None:
            allocation = torch.empty(offset + alignment - 1, dtype=torch.uint8, device=device)
            storage = allocation[-allocation.data_ptr() % alignment:][:offset]
        if (storage.dtype != torch.uint8 or storage.ndim != 1 or not storage.is_contiguous()
                or storage.data_ptr() % alignment or storage.numel() < offset):
            raise ValueError("arena storage must be an aligned contiguous uint8 buffer of sufficient size")
        self.buffer = storage[:offset]
        for name, (start, size, shape, dtype) in slices.items():
            setattr(self, name, storage.narrow(0, start, size).view(dtype).view(shape))
        self.gdn_pending_keep = self.gdn_pending_keep[:, 0]
        self.gdn_pending_keep.zero_()
        self.tree_meta.zero_()
        if has_ple and ple_output:
            self.ple_output = self.ple_trace[:9]
            self.ple_trace = self.ple_trace[:tokens]


_INDEX_INV_FREQ_CACHE: dict[tuple[int, float, str], torch.Tensor] = {}


def _history_layout(history):
    if history.shape == (30, 3, 8192) and history.is_contiguous():
        return 1, 8192
    if history.shape == (30, 8192, 3) and history.is_contiguous():
        return 1, 1
    if history.shape == (30, 1024, 3, 8) and history.is_contiguous():
        return 8, 8
    raise ValueError(f"unsupported GDN conv history layout {tuple(history.shape)}")


def _index_inv_freq(rotary_half, theta, device):
    key = (int(rotary_half), float(theta), str(device))
    cached = _INDEX_INV_FREQ_CACHE.get(key)
    if cached is None:
        exponent = torch.arange(0, rotary_half, dtype=torch.float64, device="cpu") * (2.0 / (2 * rotary_half))
        cached = (1.0 / (float(theta) ** exponent)).to(dtype=torch.float32, device=device)
        _INDEX_INV_FREQ_CACHE[key] = cached
    return cached


def _load_commit_kernel():
    return load_runtime_host().triton_helper_family("verify_state")._commit


def _load_flush_pending_gdn_kernel():
    return load_runtime_host().triton_helper_family("verify_state")._flush_pending_gdn


def _load_compact_fp8_kernel():
    return load_runtime_host().triton_helper_family("verify_state")._compact_fp8_kv


def _compact_fp8_kv(paged, keep, path):
    cache, config = paged.kv_caches, paged.config
    return launch_helper_kernel(
        "verify_state._compact_fp8_kv", _load_compact_fp8_kernel, (config.num_layers, 2),
        (cache.view(torch.uint8), paged.seq_lens, paged.block_table, keep, path,
         config.block_size, config.num_kv_heads, config.head_dim, *cache.stride()[:3]),
        {"num_warps": 4}, device=cache.device,
    )


def verify_commit_fused_960cta(
    state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm, trace, *,
    n_keep=None, n_keep_ptr=None, rotary_half=32, theta=10_000_000.0, epsilon=1e-6, pooled_ready=False,
    lazy_gdn=False, has_index: bool = True, has_ple: bool = True,
    accept_path_packed: int = 0, paged=None,
):
    """Publish the accepted prefix via direct binary if bundled, else Triton.

    Linear KV publishes its sequence length directly. A noncontiguous accepted
    path moves both FP8 payload and token-local scales before publishing length.
    Scratch rows beyond the committed length can retain rejected values.
    """
    if n_keep_ptr is None:
        if type(n_keep) is not int or not 1 <= n_keep <= trace.tokens:
            raise ValueError(f"n_keep must be an integer in 1..{trace.tokens}")
    elif (n_keep is not None or n_keep_ptr.numel() != 1 or n_keep_ptr.dtype != torch.int32
          or n_keep_ptr.device != state.device):
        raise ValueError("n_keep_ptr must be a single int32 value on the state device")
    if lazy_gdn and n_keep_ptr is not None:
        raise ValueError("Lazy GDN commit requires a host accepted-prefix length")
    pack, row_stride = _history_layout(conv)
    has_index = has_index and trace.has_index
    has_ple = has_ple and trace.has_ple
    if accept_path_packed:
        slots = [(accept_path_packed >> (4 * index)) & 15 for index in range(n_keep or 0)]
        if (n_keep_ptr is not None or has_index or has_ple or paged is None
                or paged.config.kv_quant != "fp8_e4m3" or not slots or slots[0] != 0
                or slots[-1] >= trace.tokens or any(a >= b for a, b in zip(slots[:-1], slots[1:], strict=True))):
            raise ValueError("Tree commit requires an increasing accepted path and an FP8 paged cache.")
        if accept_path_packed >= 1 << 63:
            accept_path_packed -= 1 << 64
        _compact_fp8_kv(paged, n_keep, accept_path_packed)
    inv_freq = None if pooled_ready or not has_index else _index_inv_freq(rotary_half, theta, state.device)
    grid = max(30, 10 * has_index + 32 * has_ple) if lazy_gdn else 960
    args = (
        state, conv, ple, paged_lengths, index_cache, index_lengths, index_table, index_norm,
        trace.gdn_conv_qkv, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay,
        trace.ple_trace, trace.index_raw, trace.index_tail, trace.index_base,
        n_keep if n_keep_ptr is None else n_keep_ptr, n_keep_ptr is not None, pack, row_stride,
        rotary_half, theta, epsilon, pooled_ready, trace.tokens, trace.ple_ring, inv_freq, lazy_gdn,
    )
    if accept_path_packed:
        args += (has_index, has_ple, accept_path_packed)
    elif not (has_index and has_ple):
        args += (has_index, has_ple)
    return launch_helper_kernel(
        "verify_state._commit_lazy_path" if lazy_gdn else "verify_state._commit",
        _load_commit_kernel,
        (grid,),
        args,
        {"num_warps": 8},
        device=state.device,
    )


def flush_pending_gdn(state, trace, keep):
    """Publish a deferred recurrent prefix via direct binary if bundled, else Triton."""
    args = (state, trace.gdn_trace_k, trace.gdn_trace_delta, trace.gdn_trace_decay, keep, trace.tokens)
    return launch_helper_kernel(
        "verify_state._flush_pending_gdn_path",
        _load_flush_pending_gdn_kernel,
        (state.shape[0] * 32,),
        args,
        {"num_warps": 8},
        device=state.device,
    )


__all__ = [
    "VerifyTraceArena",
    "flush_pending_gdn",
    "verify_commit_fused_960cta",
]
