# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR-typed checkpoint access and model-specific storage bindings."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.compiler.core.importer.core.checkpoint_types import Checkpoint as Checkpoint
from flagmega.compiler.core.importer.core.checkpoint_types import TensorInfo as TensorInfo
from flagmega.compiler.core.importer.core.checkpoint_types import _TypedCheckpoint
from flagmega.compiler.core.importer.core.gguf_checkpoint import GGUFCheckpoint as GGUFCheckpoint
from flagmega.compiler.core.importer.core.gguf_checkpoint import _gguf_positive_int as _gguf_positive_int
from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import (
    DictStorage,
    SafetensorsStorage,
)
from flagmega.io.checkpoint_storage import (
    TensorByteRange as TensorByteRange,
)
from flagmega.ir import DType


class DirectoryCheckpoint(SafetensorsStorage, _TypedCheckpoint):
    def __init__(self, root: str | Path, *, integrity_report: str | Path | None = None) -> None:
        super().__init__(root)
        if self._single_shard and not self._config:
            import flagmega.compiler.core.importer.core.model  # noqa: F401
            from flagmega.compiler.core.importer.core.registry import identify_checkpoint_component

            self._config = identify_checkpoint_component(self.keys)
        if integrity_report is not None:
            self.attach_integrity_report(integrity_report)

    def quantization_of(self, key: str) -> str | None:
        """Return the encoding while tensor_info describes physical storage."""
        info = self.tensor_info(key)
        if info.dtype != DType.UINT8 or not key.endswith(".weight"):
            return None
        from flagmega.compiler.core.importer.formats.nvfp4 import nvfp4_layout

        return "nvfp4" if nvfp4_layout(self, key) is not None else None


class MemoryCheckpoint(DictStorage, _TypedCheckpoint):
    def __init__(
        self, config: Mapping[str, Any], tensors: Mapping[str, TensorInfo], values: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(config, {key: info._to_raw() for key, info in tensors.items()}, values)

    def quantization_of(self, key: str) -> None:
        self.raw_tensor_meta(key)
        return None


def checkpoint_from_path(path: str | Path, *, in_place_gguf: bool = False) -> Checkpoint:
    """Open a safetensors directory, safetensors file, GGUF file, or INT4 ONNX directory."""

    value = Path(path)
    if in_place_gguf:
        if not (value.is_file() and value.suffix.lower() == ".gguf"):
            raise ImporterError("--in-place-gguf requires a .gguf checkpoint file.")
        from flagmega.compiler.core.importer.gguf_in_place import InPlaceGGUFCheckpoint

        return InPlaceGGUFCheckpoint(value)
    if value.is_file() and value.suffix.lower() == ".gguf":
        try:
            return GGUFCheckpoint(value)
        except ImporterError as error:
            if "Unsupported GGUF checkpoint architecture" not in str(error):
                raise
            from flagmega.compiler.core.importer.gguf_in_place import InPlaceGGUFCheckpoint

            return InPlaceGGUFCheckpoint(value)
    from flagmega.compiler.core.importer.formats.onnx_int4 import OnnxInt4Checkpoint

    if OnnxInt4Checkpoint.accepts(value):
        return OnnxInt4Checkpoint(value)
    return DirectoryCheckpoint(value)


SafetensorsCheckpoint = DirectoryCheckpoint


GgufCheckpoint = GGUFCheckpoint
