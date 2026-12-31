# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Readonly image entry, zero-chunk, and storage-key helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path

from flagmega.io.file_integrity import write_json_atomic as _write_json_atomic
from flagmega.ir import IRModule
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import data_type_to_data
from flagmega.weight_quantization import INT8_WEIGHT_QUANTIZATION

_HASH_CHUNK_BYTES = 8 * 1024 * 1024
_ZERO_HASH_CHUNK = bytes(_HASH_CHUNK_BYTES)


def write_json_atomic(path: str | Path, value: object) -> None:
    _write_json_atomic(path, value)


def _zero_chunks(offset: int, nbytes: int):
    for start in range(0, nbytes, _HASH_CHUNK_BYTES):
        count = min(nbytes - start, _HASH_CHUNK_BYTES)
        yield {
            "offset": offset + start,
            "nbytes": count,
            "sha256": hashlib.sha256(memoryview(_ZERO_HASH_CHUNK)[:count]).hexdigest(),
        }


def _rdata_entry(buffer, *, int8: bool = False) -> dict[str, object]:
    return {
        "buffer": buffer.id,
        "key": buffer.weight_key,
        "dtype": data_type_to_data(buffer.dtype),
        "shape": list(buffer.shape),
        "offset": buffer.offset,
        "nbytes": buffer.nbytes,
        **({"weight_quantization": INT8_WEIGHT_QUANTIZATION} if int8 else {}),
    }


def _checkpoint_storage_key(module: IRModule, output: str) -> str | None:
    """Trace a frozen byte-preserving view to one checkpoint tensor."""
    recipe = next(
        (value for value in module.constant_recipes if output in value.outputs),
        None,
    )
    if recipe is None:
        return None
    current = recipe.node_map[output]
    visited: set[str] = set()
    while current.id not in visited:
        visited.add(current.id)
        from flagmega.ir.fusion.op_fusion import has_ops

        if has_ops(current.attrs):
            return None
        if current.op == "builtin.weight":
            return str(current.attrs["key"])
        parameters = get_definition(current.op).byte_preserving_input_parameters
        if len(parameters) != 1:
            return None
        source_id = parameters[0].read(current.inputs)
        if not isinstance(source_id, str):  # pragma: no cover - decorator contract.
            return None
        try:
            current = recipe.node_map[source_id]
        except KeyError:
            return None
    return None


__all__ = [
    "_HASH_CHUNK_BYTES",
    "_ZERO_HASH_CHUNK",
    "_checkpoint_storage_key",
    "_rdata_entry",
    "_zero_chunks",
    "write_json_atomic",
]
