# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""IR-facing checkpoint protocol and tensor lookup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from flagmega.errors import ImporterError
from flagmega.io.checkpoint_storage import CheckpointStorage, RawTensorMeta
from flagmega.ir import DType, tensor_type


@dataclass(frozen=True)
class TensorInfo:
    key: str
    dtype: DType
    shape: tuple[int, ...]
    source: str
    data_offsets: tuple[int, int] | None = None
    quant_type: str | None = None
    physical_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.dtype, DType):
            raise ImporterError(f"Tensor {self.key!r} has an invalid dtype descriptor.")
        raw = self._to_raw()
        for name in ("shape", "data_offsets", "physical_shape"):
            object.__setattr__(self, name, getattr(raw, name))

    def _to_raw(self) -> RawTensorMeta:
        return RawTensorMeta(self.key, self.dtype.value, self.shape, self.source,
                             self.data_offsets, self.quant_type, self.physical_shape)

    @property
    def storage_type(self):
        """Exact packed storage type; logical dimensions remain in TensorInfo."""
        if self.quant_type is not None:
            if self.physical_shape is None:
                raise ImporterError(f"Quantized tensor {self.key!r} requires a physical shape.")
            return tensor_type(DType.UINT8, self.physical_shape)
        return tensor_type(self.dtype, self.shape)


class Checkpoint(CheckpointStorage, Protocol):
    @property
    def keys(self) -> tuple[str, ...]: ...

    def tensor_info(self, key: str) -> TensorInfo: ...

    def quantization_of(self, key: str) -> str | None: ...


class _TypedCheckpoint(CheckpointStorage):
    def tensor_info(self, key: str) -> TensorInfo:
        raw = self.raw_tensor_meta(key)
        return TensorInfo(raw.key, DType(raw.dtype_name), raw.shape, raw.source,
                          raw.data_offsets, raw.quant_type, raw.physical_shape)
