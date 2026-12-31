# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for CompiledDFlash2DrafterRuntime shortlist initialization."""

from __future__ import annotations

import torch

from flagmega.serving.speculative.compiled_drafter import (
    CompiledDFlash2DrafterRuntime,
    CompiledDrafterConfig,
)
from flagmega.serving.speculative.vocab_map import VocabShortlist


def test_init_shortlist_buffers_casts_on_host_without_extra_device_copy(monkeypatch) -> None:
    """Shortlist init must cast selected head rows to bf16 on CPU before copying to target buffer."""
    config = CompiledDrafterConfig(
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=1,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=8,
        block_size=4,
        target_layer_ids=(0,),
    )
    vocab = VocabShortlist([3, 7, 11, 19], vocab_size=32, context_slots=4)
    head_cpu = torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16)

    expected = head_cpu.index_select(0, torch.tensor([3, 7, 11, 19], dtype=torch.int64)).to(torch.bfloat16)

    to_calls: list[tuple[tuple[int, ...], torch.device | None, torch.dtype | None]] = []
    orig_to = torch.Tensor.to

    def _recording_to(self: torch.Tensor, *args, **kwargs):
        dev = kwargs.get("device")
        dt = kwargs.get("dtype")
        to_calls.append((tuple(self.shape), torch.device(dev) if dev is not None else None, dt))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _recording_to)

    drafter = CompiledDFlash2DrafterRuntime(
        config,
        commit_fn=lambda *a: (),
        draft_fn=lambda *a: (),
        embed_fn=lambda ids: torch.zeros((ids.numel(), 16), dtype=torch.bfloat16),
        head_weights=head_cpu,
        device="cpu",
        vocab_map=vocab,
    )

    assert drafter._shortlist_head is not None
    assert drafter._shortlist_ids is not None
    assert drafter._shortlist_head.shape == (vocab.head_rows, 16)
    assert drafter._shortlist_head.dtype == torch.bfloat16
    assert torch.equal(drafter._shortlist_head[:4], expected)
    assert torch.equal(drafter._shortlist_ids[:4], torch.tensor([3, 7, 11, 19], dtype=torch.int32))
    shortlist_casts = [(dev, dt) for shape, dev, dt in to_calls if shape == (4, 16)]
    assert shortlist_casts == [(None, torch.bfloat16)]
