# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Readonly image schema and index utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

from flagmega.artifacts.source_layout import (
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
)
from flagmega.io.file_integrity import (
    _FICLONE as _FICLONE,
)
from flagmega.io.file_integrity import (
    _FICLONERANGE as _FICLONERANGE,
)
from flagmega.io.file_integrity import (
    _bind_clone_destination as _bind_clone_destination,
)
from flagmega.io.file_integrity import (
    _overlay_clone_source as _overlay_clone_source,
)
from flagmega.io.file_integrity import (
    fcntl as fcntl,
)
from flagmega.io.file_integrity import (
    write_json_atomic as _write_json_atomic,
)
from flagmega.ir import IRModule
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import data_type_to_data
from flagmega.weight_quantization import (
    INT8_WEIGHT_QUANTIZATION,
)

RDATA_INDEX_SCHEMA = "flagmega.rdata-index/v4"

RDATA_INDEX_SCHEMA_V3 = "flagmega.rdata-index/v3"

RDATA_INDEX_SCHEMA_V2 = "flagmega.rdata-index/v2"

# v1 lacks ``segment_sha256``.  Such an image can only be verified whole.
RDATA_INDEX_SCHEMA_V1 = "flagmega.rdata-index/v1"

_SUPPORTED_RDATA_INDEX_SCHEMAS = frozenset(
    {SOURCE_LAYOUT_SCHEMA, RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3,
     RDATA_INDEX_SCHEMA_V2, RDATA_INDEX_SCHEMA_V1}
)

RDATA_SEGMENT_DIGEST_KIND = "sha256-segments/v1"

RDATA_CHUNK_DIGEST_KIND = "sha256-chunks/v1"

RDATA_COMPOSITE_DIGEST_KINDS = frozenset({RDATA_SEGMENT_DIGEST_KIND, RDATA_CHUNK_DIGEST_KIND, SOURCE_LAYOUT_DIGEST})

RDATA_CACHE_SCHEMA = "flagmega.rdata-cache/v2"

# Writer scheduling, mappings and digest metadata do not change packed bytes.
# Keep the physical materializer ABI stable so verified v3 cache images remain
# reusable; the reader independently versions and validates index formats.
RDATA_MATERIALIZER_ABI = "flagmega.readonly-materialization/v3"

_HASH_CHUNK_BYTES = 8 * 1024 * 1024

_ZERO_HASH_CHUNK = bytes(_HASH_CHUNK_BYTES)

def write_json_atomic(path: str | Path, value: object) -> None:
    _write_json_atomic(path, value)

def _zero_chunks(offset, nbytes):
    for start in range(0, nbytes, _HASH_CHUNK_BYTES):
        count = min(nbytes - start, _HASH_CHUNK_BYTES)
        yield {"offset": offset + start, "nbytes": count,
               "sha256": hashlib.sha256(memoryview(_ZERO_HASH_CHUNK)[:count]).hexdigest()}

def _rdata_entry(buffer, *, int8=False) -> dict[str, object]:
    return {
        "buffer": buffer.id,
        "key": buffer.weight_key,
        "dtype": data_type_to_data(buffer.dtype),
        "shape": list(buffer.shape),
        "offset": buffer.offset,
        "nbytes": buffer.nbytes,
        # The IR dtype stays BF16 (the address layout); only the bytes differ.
        **({"weight_quantization": INT8_WEIGHT_QUANTIZATION} if int8 else {}),
    }

def _checkpoint_storage_key(module: IRModule, output: str) -> str | None:
    """Trace a frozen byte-preserving view to one checkpoint tensor.

    This consumes the op definition's named storage contract, rather than a
    list of artifact-specific op names. Any semantic transform terminates the
    trace and is evaluated normally.
    """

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
