# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Byte counts and alignment for quantized rows and panels."""

from dataclasses import dataclass
from math import lcm, prod

from flagmega.errors import IRSchemaError
from flagmega.ir.types import QuantEncoding, StorageLayout


def aligned_bytes(size: int, alignment: int) -> int:
    if type(size) is not int or size < 0 or type(alignment) is not int or alignment <= 0:
        raise IRSchemaError("Byte alignment requires a nonnegative size and a positive alignment.")
    return -(-size // alignment) * alignment


@dataclass(frozen=True)
class QuantizedStorageABI:
    """A row extent or a tiled panel span, including any physical padding."""

    shape: tuple[int, ...]
    encoding: QuantEncoding
    layout: StorageLayout = StorageLayout("row_major")

    def __post_init__(self):
        shape = tuple(self.shape)
        if not shape or any(type(size) is not int or size < 0 for size in shape):
            raise IRSchemaError("Quantized storage requires a static nonnegative shape of rank at least one.")
        if len(self.layout.tile_shape) > len(shape):
            raise IRSchemaError("Storage tile has greater rank than its tensor.")
        object.__setattr__(self, "shape", shape)

    @property
    def panel_shape(self) -> tuple[int, ...]:
        if self.layout.tile_shape:
            return self.layout.tile_shape
        return (self.shape[0],) if self.layout.kind == "col_major" else (self.shape[-1],)

    @property
    def panel_nbytes(self) -> int:
        axis = 0 if self.layout.kind == "col_major" else -1
        length = self.panel_shape[axis]
        others = self.panel_shape[1:] if axis == 0 else self.panel_shape[:-1]
        quantum = lcm(self.encoding.block_elements, self.layout.k_interleave)
        padded = aligned_bytes(length, quantum)
        return aligned_bytes(
            prod(others) * (padded // self.encoding.block_elements) * self.encoding.block_bytes,
            self.layout.alignment_bytes,
        )

    @property
    def nbytes(self) -> int:
        if not all(self.shape):
            return 0
        tile = self.panel_shape
        if self.layout.kind == "col_major":
            tile = (*tile, *(1 for _ in self.shape[len(tile):]))
        else:
            tile = (*(1 for _ in self.shape[len(tile):]), *tile)
        panels = prod(-(-size // step) for size, step in zip(self.shape, tile, strict=True))
        return panels * self.panel_nbytes
