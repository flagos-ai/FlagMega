# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical tensor types with explicit quantization and storage contracts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from typing import Literal

from flagmega.errors import IRSchemaError
from flagmega.ir.formats.quant_specs import QUANT_FORMAT_SPECS
from flagmega.ir.types.base import IRType
from flagmega.ir.types.data_type import DataType, DType, data_type, data_type_from_data, data_type_to_data
from flagmega.ir.types.dim_expr import Dimension, dim, simplify_dim
from flagmega.ir.types.distributed_type import Placement, placement_from_data

StorageKind = Literal["row_major", "col_major", "tiled_panel", "interleaved_k", "planar_expert", "swizzled_mma"]
_LAYOUT_KINDS = frozenset(StorageKind.__args__)
_FLOAT_DTYPES = frozenset({DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT8_E4M3FN})


@dataclass(frozen=True)
class QuantEncoding:
    name: str
    scheme: str
    bits_per_elem: int
    block_elements: int
    block_bytes: int
    group_shape: tuple[int, ...]
    scale_dtype: str
    symmetric: bool
    has_zero_point: bool
    rounding_contract: str = "exact"

    def __post_init__(self):
        group_shape = tuple(self.group_shape)
        object.__setattr__(self, "group_shape", group_shape)
        sizes = (self.bits_per_elem, self.block_elements, self.block_bytes, *group_shape)
        if not group_shape or any(type(size) is not int or size <= 0 for size in sizes):
            raise IRSchemaError("Quantization sizes must be positive integers.")
        if self.block_bytes * 8 < self.bits_per_elem * self.block_elements:
            raise IRSchemaError("Quantization block is too small for its codes.")
        if self.rounding_contract not in {"exact", "ggml_ordered", "relaxed"}:
            raise IRSchemaError(f"Unknown quantization rounding contract {self.rounding_contract!r}.")

    def to_data(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> QuantEncoding:
        return cls(**data)


@dataclass(frozen=True)
class StorageLayout:
    kind: StorageKind
    tile_shape: tuple[int, ...] = ()
    k_interleave: int = 1
    alignment_bytes: int = 16
    opaque_tag: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "tile_shape", tuple(self.tile_shape))
        if self.kind not in _LAYOUT_KINDS:
            raise IRSchemaError(f"Unknown storage layout {self.kind!r}.")
        if any(type(value) is not int or value <= 0 for value in (*self.tile_shape, self.k_interleave)):
            raise IRSchemaError("Storage tile and interleave sizes must be positive integers.")
        alignment = self.alignment_bytes
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise IRSchemaError("Storage alignment must be a positive power of two.")

    def to_data(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> StorageLayout:
        return cls(**data)


_ROW_MAJOR = StorageLayout("row_major")


@dataclass(frozen=True)
class QuantizedTensorType(IRType):
    logical_dtype: DataType
    shape: tuple[Dimension, ...]
    encoding: QuantEncoding
    layout: StorageLayout = _ROW_MAJOR
    placement: Placement | None = None
    device_domain: str | None = None

    def __post_init__(self):
        dtype = data_type(self.logical_dtype)
        if not isinstance(dtype, DType) or dtype not in _FLOAT_DTYPES:
            raise IRSchemaError("A quantized tensor requires a floating-point logical dtype.")
        shape = tuple(simplify_dim(value) for value in self.shape)
        if any(value.minimum is not None and value.minimum < 0 for value in shape):
            raise IRSchemaError("Quantized tensor dimensions cannot be negative.")
        if not isinstance(self.encoding, QuantEncoding) or not isinstance(self.layout, StorageLayout):
            raise IRSchemaError("Quantized tensors require a QuantEncoding and StorageLayout.")
        if self.placement is not None and not isinstance(self.placement, Placement):
            raise IRSchemaError("Quantized tensor placement must be a Placement or None.")
        if self.device_domain is not None and (
            not isinstance(self.device_domain, str)
            or not self.device_domain
            or self.device_domain.strip() != self.device_domain
        ):
            raise IRSchemaError(
                f"QuantizedTensorType device_domain must be a non-empty stripped string, got {self.device_domain!r}."
            )
        object.__setattr__(self, "logical_dtype", dtype)
        object.__setattr__(self, "shape", shape)

    @property
    def rank(self) -> int:
        return len(self.shape)

    def to_data(self) -> dict[str, object]:
        data: dict[str, object] = {
            "kind": "quantized_tensor",
            "logical_dtype": data_type_to_data(self.logical_dtype),
            "shape": [value.to_data() for value in self.shape],
            "encoding": self.encoding.to_data(),
            "layout": self.layout.to_data(),
        }
        if self.placement is not None:
            data["placement"] = self.placement.to_data()
        if self.device_domain is not None:
            data["device_domain"] = self.device_domain
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> QuantizedTensorType:
        raw_placement = data.get("placement")
        raw_domain = data.get("device_domain")
        return cls(
            data_type_from_data(data["logical_dtype"]),
            tuple(Dimension.from_data(value) for value in data["shape"]),
            QuantEncoding.from_data(data["encoding"]),
            StorageLayout.from_data(data.get("layout", {"kind": "row_major"})),
            placement_from_data(raw_placement) if raw_placement is not None else None,
            device_domain=None if raw_domain is None else str(raw_domain),
        )


@cache
def quant_encoding(name: str) -> QuantEncoding:
    try:
        spec = QUANT_FORMAT_SPECS[name]
    except KeyError as error:
        raise IRSchemaError(f"Unknown quantization encoding {name!r}.") from error
    return QuantEncoding(name=name, group_shape=(1, spec.block_elements), **asdict(spec))


def registered_quant_encodings() -> tuple[str, ...]:
    return tuple(QUANT_FORMAT_SPECS)


def quantized_tensor_type(
    logical_dtype: DataType | str,
    shape: Sequence[int | str | Dimension],
    encoding: QuantEncoding | str,
    layout: StorageLayout = _ROW_MAJOR,
    *,
    device_domain: str | None = None,
) -> QuantizedTensorType:
    encoding = quant_encoding(encoding) if isinstance(encoding, str) else encoding
    return QuantizedTensorType(
        data_type(logical_dtype), tuple(dim(value) for value in shape), encoding, layout,
        device_domain=device_domain,
    )
