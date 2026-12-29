# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve checkpoint-derived speculative decoding taps."""

from __future__ import annotations

import os
from pathlib import Path

from flagmega.errors import ImporterError

_DFLASH_TAPS = (20, 24, 28, 32, 36)


def _dflash_tap_layers(layers):
    raw = os.environ.get("FLAGMEGA_QWEN4_DFLASH_TAPS")
    try:
        taps = _DFLASH_TAPS if raw is None else tuple(int(layer) for layer in raw.split(","))
    except ValueError as error:
        raise ImporterError("FLAGMEGA_QWEN4_DFLASH_TAPS requires comma-separated layer numbers.") from error
    if len(taps) != len(_DFLASH_TAPS) or tuple(sorted(set(taps))) != taps or any(
            layer not in layers for layer in taps):
        raise ImporterError("DFlash2 requires five distinct, ascending, zero-based target input layer numbers.")
    return taps


def _checkpoint_dflash_tap_layers(checkpoint):
    """The target layers a DFlash2 drafter shipped beside the checkpoint reads, or ()."""
    import json

    raw_path = getattr(checkpoint, "root", None) or getattr(checkpoint, "path", None)
    if raw_path is None:
        return ()
    path = Path(raw_path)
    folder = (path if path.is_dir() else path.parent) / "dflash2"
    for meta in sorted(folder.glob("*.onnx.json")) if folder.is_dir() else ():
        try:
            payload = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        layers = payload.get("target_layer_ids") if isinstance(payload, dict) else None
        if isinstance(layers, list) and layers:
            return tuple(int(layer) for layer in layers)
    return ()
