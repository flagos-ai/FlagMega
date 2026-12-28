# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read ONNX initializer metadata from the protobuf wire format."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flagmega.errors import ImporterError

_FLOAT, _UINT8, _INT64, _FLOAT16, _FLOAT8E4M3FN = 1, 2, 7, 10, 17
_NUMPY = {_FLOAT: "<f4", _UINT8: "u1", _INT64: "<i8", _FLOAT16: "<f2", _FLOAT8E4M3FN: "u1"}


@dataclass(frozen=True)
class Initializer:
    dtype: int
    shape: tuple[int, ...]
    path: Path
    offset: int
    nbytes: int

    def array(self):
        import numpy as np

        if self.dtype not in _NUMPY:
            raise ImporterError(f"Unsupported ONNX initializer dtype code {self.dtype}.")
        if self.nbytes == 0:
            return np.empty(self.shape, dtype=_NUMPY[self.dtype])
        values = np.memmap(self.path, np.uint8, "r", self.offset, (self.nbytes,))
        return values.view(_NUMPY[self.dtype]).reshape(self.shape)

def _fields(buffer, position, end):
    def varint(position):
        value = shift = 0
        while True:
            if position >= end:
                raise ImporterError("Truncated protobuf varint in ONNX model.")
            byte = buffer[position]
            position += 1
            value |= (byte & 127) << shift
            if byte < 128:
                return value, position
            shift += 7

    while position < end:
        tag, position = varint(position)
        wire = tag & 7
        if wire == 0:
            value, position = varint(position)
        elif wire == 2:
            size, position = varint(position)
            value = (position, position + size)
            position += size
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = (position, position + size)
            position += size
        else:
            raise ImporterError(f"Unsupported protobuf wire type {wire}.")
        yield tag >> 3, wire, value

def read_initializers(path: Path) -> dict[str, Initializer]:
    """Locate the initializers of an ONNX model; no tensor data is read."""
    buffer = path.read_bytes()
    result = {}
    for field, _, graph in _fields(buffer, 0, len(buffer)):
        if field != 7:
            continue
        for field, _, tensor in _fields(buffer, *graph):
            if field != 5:
                continue
            shape, dtype, name, inline, external = [], 0, "", None, {}
            for field, wire, value in _fields(buffer, *tensor):
                if field == 1:
                    if wire == 0:
                        shape.append(value)
                    else:
                        # Packed dims: reuse the varint reader by scanning plain bytes.
                        number = shift = 0
                        for byte in buffer[slice(*value)]:
                            number |= (byte & 127) << shift
                            shift += 7
                            if byte < 128:
                                shape.append(number)
                                number = shift = 0
                elif field == 2:
                    dtype = value
                elif field == 8:
                    name = buffer[slice(*value)].decode()
                elif field == 9:
                    inline = value
                elif field == 13:
                    entry = {key: buffer[slice(*text)].decode() for key, _, text in _fields(buffer, *value)}
                    external[entry.get(1, "")] = entry.get(2, "")
            if inline is not None:
                result[name] = Initializer(dtype, tuple(shape), path, inline[0], inline[1] - inline[0])
            elif "location" in external:
                data = (path.parent / external["location"]).resolve()
                if not data.is_relative_to(path.parent.resolve()):
                    raise ImporterError(f"ONNX tensor {name!r} points outside {path.parent}.")
                offset = int(external.get("offset", 0))
                length = (
                    int(external["length"])
                    if "length" in external
                    else max(0, data.stat().st_size - offset)
                )
                result[name] = Initializer(dtype, tuple(shape), data, offset, length)
    return result
