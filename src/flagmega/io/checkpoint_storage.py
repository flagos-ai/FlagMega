# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Lazy access to safetensors and GGUF storage.

The GGUF reader deliberately exposes quantized tensors as their packed byte
range.  Quantized weights are never dequantized on the host; consumers can
use raw metadata to identify the encoding.
"""

from __future__ import annotations

from pathlib import Path

from flagmega.io.gguf_storage import GgufStorage as GgufStorage
from flagmega.io.safetensors_storage import SafetensorsStorage as SafetensorsStorage
from flagmega.io.storage_types import CheckpointStorage as CheckpointStorage
from flagmega.io.storage_types import DictStorage as DictStorage
from flagmega.io.storage_types import RawTensorMeta as RawTensorMeta
from flagmega.io.storage_types import TensorByteRange as TensorByteRange


def open_checkpoint_storage(path: str | Path, *, revision: str | None = None) -> CheckpointStorage:
    """Open local storage. For a versioned snapshot, pass its resolved path."""
    value = Path(path)
    if value.is_file() and value.suffix.lower() == ".gguf":
        return GgufStorage(value)
    return SafetensorsStorage(value)
