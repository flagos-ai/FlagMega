# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""DFlash2 checkpoint validation, specialization and weight conversion."""

from __future__ import annotations

import torch

from flagmega.runtime.programs.speculative_draft.dflash2_vocabulary import MASK_ID, TAP_LAYERS, VOCAB_SIZE, WINDOW


def _kernels():
    from flagmega.contracts.runtime import load_runtime_host

    return load_runtime_host().triton_helper_family("dflash2")


def _release_commit_words(event, _words):
    # The graph reads pinned words directly, so retain the allocation through
    # the last asynchronous replay even if its session is immediately dropped.
    event.synchronize()

def _row_int8(weight, device, *, group=None):
    """Symmetric INT8 with one scale per row or per group of 32 values."""
    width = weight.shape[1]
    size = width if group is None else group
    codes = torch.empty(weight.shape, device=device, dtype=torch.int8)
    scales = torch.empty(
        (len(weight), width // size), device=device,
        dtype=torch.float32 if group is None else torch.float16,
    )
    # Bound temporary device allocations when attaching beside the target model.
    for offset in range(0, len(weight), 256):
        rows = weight[offset:offset + 256]
        value = rows.to(device=device, dtype=torch.float32, copy=True).view(len(rows), width // size, size)
        scale = value.abs().amax(dim=2) / 127
        reciprocal = torch.where(scale > 0, scale.reciprocal(), 0)
        value.mul_(reciprocal[:, :, None])
        if group is None:
            value.round_()
        else:
            # Q8_0 rounds half away from zero against the FP32 scale.
            value.copy_(value.sign() * (value.abs() + 0.5).floor())
        value.clamp_(-127, 127)
        codes[offset:offset + len(rows)].copy_(value.view_as(rows))
        scales[offset:offset + len(rows)].copy_(scale)
    return codes, scales

def _check_config(config):
    from flagmega.runtime.programs.dflash2_drafter import HIDDEN

    supported = {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": HIDDEN,
        "vocab_size": VOCAB_SIZE,
        "num_hidden_layers": len(TAP_LAYERS),
        "intermediate_size": 6144,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "is_causal": True,
        "sliding_window": WINDOW,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e7,
        "partial_rotary_factor": 1.0,
        "rope_is_neox_style": True,
        "use_gemma_norm": False,
        "attention_bias": False,
        "attention_sink_bias": False,
        "hidden_act": "silu",
        "layer_types": ["sliding_attention"] * len(TAP_LAYERS),
    }
    draft = {
        "block_size": 8,
        "target_layer_ids": list(TAP_LAYERS),
        "mask_token_id": MASK_ID,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "attention_mode": "gqa",
        "output_multiplier": 1.0,
        "attention_sink_bias": False,
        "attention_value_scale": None,
        "final_logit_softcapping": None,
        "projector_type": None,
    }
    for section, expected in ((config, supported), (config.get("dflash_config", {}), draft)):
        for key, value in expected.items():
            if section.get(key) != value:
                raise ValueError(f"unsupported DFlash2 config {key}={section.get(key)!r}")
