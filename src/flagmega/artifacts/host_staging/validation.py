# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validation and ABI verification for host-staged n-gram lookup descriptors."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.artifacts.core.manifest import resolve_artifact_path
from flagmega.artifacts.core.verification import verified_source_digest
from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import hash_file
from flagmega.ir import DType, TensorType, logical_type, tensor_type
from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements
from flagmega.ir.schemas.host_staging import HOST_STAGING_DIMENSIONS as _DIMENSIONS
from flagmega.ir.schemas.host_staging import HOST_STAGING_INDEX_FIELDS as _INDEX_FIELDS
from flagmega.ir.schemas.host_staging import host_staging_state_count
from flagmega.ir.schemas.host_staging import host_staging_table_indices as _table_indices
from flagmega.ir.schemas.states.speculative_verify import verify_uses_external_head
from flagmega.ir.types.dim_expr import dim_min

HOST_STAGING_SCHEMA = "flagmega.host-staging/v1"
HOST_STAGING_SOURCE_KIND = "host_staging.source/v1"

_HOST_DTYPES = {"uint8": DType.UINT8, "bfloat16": DType.BFLOAT16, "float32": DType.FLOAT32}


def _object_list(value, label):
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(item, Mapping) for item in value):
        raise ArtifactError(f"Host staging {label} must be a nonempty list of objects.")
    return value


def _integers(values, count, *, minimum=None):
    return (
        isinstance(values, (list, tuple))
        and len(values) == count
        and all(type(value) is int and (minimum is None or value >= minimum) for value in values)
    )


def _validate_descriptor(descriptor):
    if not isinstance(descriptor, Mapping) or descriptor.get("schema") != HOST_STAGING_SCHEMA:
        raise ArtifactError("Invalid host staging schema.")
    tables = descriptor.get("tables")
    embedding = descriptor.get("token_embedding")
    if tables or embedding is None or not isinstance(tables, (tuple, list)):
        tables = _object_list(tables, "tables")
    vocab, eos, ngram, heads, per_ngram = (
        descriptor.get(name, 0 if not tables and name not in _DIMENSIONS[:2] else None)
        for name in _DIMENSIONS
    )
    state_count = descriptor.get("state_count", 3)
    if type(state_count) is not int or state_count not in (2, 3):
        raise ArtifactError("Invalid host staging state count.")
    if not _integers((vocab, eos, ngram, heads, per_ngram), 5, minimum=0) or not 0 <= eos < vocab:
        raise ArtifactError("Invalid host staging vocabulary or n-gram dimensions.")
    embedding_only = not tables and (ngram, heads, per_ngram) == (0, 0, 0)
    if not embedding_only and (ngram < 2 or not per_ngram or heads != (ngram - 1) * per_ngram):
        raise ArtifactError("Invalid host staging vocabulary or n-gram dimensions.")
    sources = _object_list(descriptor.get("sources"), "sources")
    if not _integers([source.get("nbytes") for source in sources], len(sources), minimum=1):
        raise ArtifactError("Host staging source sizes must be positive integers.")
    if descriptor.get("storage") is not None:
        raise ArtifactError("Unknown host staging storage kind.")
    used_sources = set()
    if embedding is not None:
        used_sources.add(_validate_token_embedding(embedding, sources, vocab, 1 + state_count + 2 * len(tables)))
    for index, table in enumerate(tables):
        indices = _table_indices(index, state_count)
        if any(type(table.get(key)) is not int or table[key] != value for key, value in indices.items()):
            raise ArtifactError("Invalid host staging entry indices.")
        row_bytes, dtype, shape = (table.get(key) for key in ("row_bytes", "host_dtype", "host_shape"))
        source_dtype = table.get("source_dtype", dtype)
        fp8 = source_dtype == "float8_e4m3fn"
        encoding = table.get("encoding")
        q8_0 = encoding == "q8_0"
        native = encoding == "gguf"
        ggml_type = table.get("ggml_type")
        supported_native = {"IQ4_NL", "Q4_0", "Q8_0"}
        native_type = isinstance(ggml_type, str) and ggml_type in supported_native
        if native and not native_type:
            raise ArtifactError("Invalid native host staging table encoding.")
        if (
            type(row_bytes) is not int
            or row_bytes <= 0
            or not _integers(shape, 2, minimum=1)
            or not isinstance(dtype, str)
            or dtype not in _HOST_DTYPES
            or (fp8 and (dtype == "uint8" or tuple(shape) != (1, heads * row_bytes)))
            or encoding not in (None, "q8_0", "gguf")
            or (native and (
                dtype != "float32"
                or row_bytes % BLOCK_BYTES[ggml_type]
                or tuple(shape) != (1, heads * row_bytes // BLOCK_BYTES[ggml_type] * block_elements(ggml_type))
            ))
            or (q8_0 and (
                source_dtype != "q8_0"
                or dtype == "uint8"
                or type(table.get("block_size")) is not int
                or table["block_size"] != 32
                or row_bytes % 34
                or tuple(shape) != (1, heads * (row_bytes // 34) * 32)
            ))
            or (not fp8 and not q8_0 and not native and (
                source_dtype != dtype
                or dtype == "float32"
                or prod(shape) * _HOST_DTYPES[dtype].itemsize != heads * row_bytes
            ))
            or (dtype == "uint8" and tuple(shape) != (heads, row_bytes))
            or (dtype != "uint8" and shape[0] != 1)
            or (not fp8 and dtype == "bfloat16" and row_bytes % 2)
        ):
            raise ArtifactError("Invalid host staging row storage.")
        multipliers, sizes, offsets = (table.get(key) for key in ("multipliers", "sizes", "offsets"))
        if (
            not _integers(multipliers, ngram)
            or not _integers(sizes, heads, minimum=1)
            or not _integers(offsets, heads, minimum=0)
        ):
            raise ArtifactError("Invalid host staging n-gram lookup parameters.")
        _validate_table_shards(table, sources, used_sources, row_bytes, fp8, q8_0, sizes, offsets)
    if used_sources != set(range(len(sources))):
        raise ArtifactError("Host staging contains an unused source.")


def _validate_token_embedding(embedding, sources, vocab, embedding_index):
    if not isinstance(embedding, Mapping):
        raise ArtifactError("Host token embedding must be an object.")
    source, offset, nbytes, parameter = (
        embedding.get(key) for key in ("source", "offset", "nbytes", "rows_parameter_index")
    )
    shape = embedding.get("host_shape")
    padding = embedding.get("padding_idx")
    encoding = embedding.get("encoding")
    q8_0 = encoding == "q8_0"
    width = shape[1] if _integers(shape, 2, minimum=1) else 0
    row_bytes = embedding.get("row_bytes") if q8_0 else width * DType.BFLOAT16.itemsize
    if (
        not _integers((source, offset, nbytes, parameter), 4, minimum=0)
        or source >= len(sources)
        or not _integers(shape, 2, minimum=1)
        or shape[0] != 1
        or encoding not in (None, "q8_0")
        or (q8_0 and (
            type(row_bytes) is not int
            or width % 32
            or row_bytes != width // 32 * 34
            or type(embedding.get("block_size")) is not int
            or embedding["block_size"] != 32
            or offset != 0
            or nbytes != sources[source]["nbytes"]
        ))
        or nbytes != vocab * row_bytes
        or offset + nbytes > sources[source]["nbytes"]
        or parameter != embedding_index
        or (padding is not None and (type(padding) is not int or not 0 <= padding < vocab))
    ):
        raise ArtifactError("Invalid host token embedding range or entry index.")
    return source


def _validate_table_shards(table, sources, used_sources, row_bytes, fp8, q8_0, sizes, offsets):
    previous_end = 0
    for shard in _object_list(table.get("shards"), "table shards"):
        source, offset, nbytes, row_end = (shard.get(key) for key in ("source", "offset", "nbytes", "row_end"))
        if (
            not _integers((source, offset, nbytes, row_end), 4, minimum=0)
            or source >= len(sources)
            or row_end <= previous_end
            or nbytes != (row_end - previous_end) * row_bytes
            or (q8_0 and (offset != 0 or nbytes != sources[source]["nbytes"]))
            or offset + nbytes > sources[source]["nbytes"]
        ):
            raise ArtifactError("Invalid host staging shard byte range.")
        used_sources.add(source)
        scale = shard.get("weight_scale")
        if fp8:
            if not isinstance(scale, Mapping) or type(scale.get("per_row")) is not bool:
                raise ArtifactError("FP8 host staging requires a scalar or per-row FP32 weight scale.")
            source, offset, nbytes = (scale.get(key) for key in ("source", "offset", "nbytes"))
            count = row_end - previous_end if scale["per_row"] else 1
            if (
                not _integers((source, offset, nbytes), 3, minimum=0)
                or source >= len(sources)
                or nbytes != 4 * count
                or offset + nbytes > sources[source]["nbytes"]
            ):
                raise ArtifactError("Invalid FP8 host staging weight scale byte range.")
            used_sources.add(source)
        elif scale is not None:
            raise ArtifactError("Host staging weight scales require FP8 rows.")
        previous_end = row_end
    if any(size + offset > previous_end for size, offset in zip(sizes, offsets, strict=True)):
        raise ArtifactError("Host staging lookup exceeds its sharded table.")


def _verify_host_staging_entry_shape(module, entry, parameters, tables, embedding, descriptor, tokens, state_count):
    slots = int(module.metadata.get("rollback_slots", tokens - 1))
    external_head = verify_uses_external_head(module.metadata)
    head_outputs = 0 if external_head else 2
    param_base = 1 + state_count
    base_outputs = head_outputs + state_count + len(tables)
    has_taps = "dflash_tap_layers" in module.metadata
    taps_only = module.metadata.get("prefill_taps_only") is True
    auxiliary_count = (1 if taps_only else 2) if has_taps else 0
    if tokens > 1:
        extra = len(entry.outputs) - (2 + state_count + len(tables)) - slots - (len(tables) if slots else 0) - 1
        if (
            len(parameters) != param_base + 2 * len(tables) + (embedding is not None) + slots + (slots > 0)
            + 2 * bool(module.metadata.get("prefill_kept_rows"))
            or extra not in (0, 1)
        ):
            raise ArtifactError("Host staging table count does not match the entry ABI.")
        expected_shape = (tokens if slots else 1, descriptor["vocab_size"])
    else:
        if (
            len(parameters) != param_base + 2 * len(tables) + (embedding is not None)
            or len(entry.outputs) != base_outputs + auxiliary_count
        ):
            raise ArtifactError("Host staging table count does not match the entry ABI.")
        if external_head:
            states_in = tuple(module.node_map[node].type for node in parameters[1:param_base])
            states_out = tuple(module.node_map[node].type for node in entry.outputs[:state_count])
            if not has_taps or taps_only or states_out != states_in:
                raise ArtifactError("External verification head requires state and tap outputs.")
            return head_outputs, has_taps, taps_only, auxiliary_count
        expected_shape = (1, descriptor["vocab_size"])
    logits = logical_type(module.node_map[entry.outputs[0]].type)
    if (
        not isinstance(logits, TensorType)
        or tuple(dim.fixed_value if dim.is_fixed else None for dim in logits.shape) != expected_shape
    ):
        raise ArtifactError("Host staging vocabulary does not match the entry logits shape.")
    return head_outputs, has_taps, taps_only, auxiliary_count


def verify_host_staging_abi(module, descriptor):
    tables = descriptor["tables"]
    entry = module.function_map[module.entry]
    bank = module.metadata.get("expert_bank")
    if bank is not None:
        from flagmega.ir.bufferization.memory_pool import ExpertBank

        internal = ExpertBank.from_data(bank).roots.keys() - {"stage_base"}
        parameters = tuple(value for value in entry.parameters if value not in internal)
    else:
        parameters = entry.parameters
    embedding = descriptor.get("token_embedding")
    metadata = module.metadata.get("host_token_embedding")
    if (embedding is None) != (metadata is None):
        raise ArtifactError("Host token embedding descriptor does not match the entry ABI.")
    if module.metadata.get("host_table_storage") == "q8_0" and (
        embedding is None
        or embedding.get("encoding") != "q8_0"
        or any(table.get("encoding") != "q8_0" for table in tables)
    ):
        raise ArtifactError("Q8_0 host table staging requires Q8_0 storage descriptors.")
    state_count = host_staging_state_count(module.metadata)
    if descriptor.get("state_count", 3) != state_count:
        raise ArtifactError("Host staging state count does not match the entry ABI.")
    tokens = int(module.metadata.get("tokens_per_call", 1))
    head_outputs, has_taps, taps_only, auxiliary_count = _verify_host_staging_entry_shape(
        module, entry, parameters, tables, embedding, descriptor, tokens, state_count,
    )
    ids_node = module.node_map.get(parameters[0])
    ids = logical_type(ids_node.type) if ids_node is not None else None
    if has_taps and tokens == 1:
        taps = logical_type(module.node_map[entry.outputs[-auxiliary_count]].type)
        head_input = None if taps_only else logical_type(module.node_map[entry.outputs[-1]].type)
        if not isinstance(ids, TensorType) or ids.rank != 1:
            raise ArtifactError("DFlash2 host staging requires a vector of token IDs.")
        window = module.metadata.get("prefill_tap_window")
        tap_rows = dim_min(ids.shape[0], window) if window else ids.shape[0]
        if (
            taps != tensor_type(DType.BFLOAT16, (tap_rows, 10240))
            or (not taps_only and head_input != tensor_type(DType.FLOAT32, (ids.shape[0], 2048)))
        ):
            raise ArtifactError("DFlash2 tap and head outputs do not match the host staging ABI.")

    def expected_row(dtype, shape):
        if shape[0] == 1 and dtype != DType.UINT8 and isinstance(ids, TensorType) and ids.rank == 1:
            return tensor_type(dtype, (ids.shape[0], *shape[1:]))
        return tensor_type(dtype, (tokens * shape[0], *shape[1:]))

    if embedding is not None:
        embedding_index = 1 + state_count + 2 * len(tables)
        if embedding["rows_parameter_index"] != embedding_index:
            raise ArtifactError("Host token embedding index does not match the entry ABI.")
        parameter = parameters[embedding_index]
        row = logical_type(module.node_map[parameter].type)
        if (
            parameter != "token_embedding_row"
            or not isinstance(row, TensorType)
            or row.dtype not in (
                (DType.BFLOAT16, DType.FLOAT32) if embedding.get("encoding") == "q8_0" else (DType.BFLOAT16,)
            )
            or row.dtype.value != embedding.get("host_dtype", "bfloat16")
            or row != expected_row(row.dtype, embedding["host_shape"])
            or metadata.get("width") != embedding["host_shape"][1]
            or metadata.get("padding_idx") != embedding["padding_idx"]
        ):
            raise ArtifactError("Host token embedding row does not match the entry ABI.")
    for table in tables:
        rows, history = (logical_type(module.node_map[parameters[table[key]]].type) for key in _INDEX_FIELDS[:2])
        output_index = table[_INDEX_FIELDS[2]] - (2 - head_outputs)
        next_history = logical_type(module.node_map[entry.outputs[output_index]].type)
        if rows != expected_row(_HOST_DTYPES[table["host_dtype"]], table["host_shape"]) or not isinstance(
            history, TensorType
        ) or history != next_history:
            raise ArtifactError("Host staging rows or history do not match the entry ABI.")


def verify_host_staging_payload(artifact, sources):
    for source in sources:
        path = resolve_artifact_path(artifact, source["path"])
        if path.stat().st_size != source["nbytes"]:
            raise ArtifactError(f"Host staging source size mismatch: {source['path']}.")
        if verified_source_digest(path, source["sha256"], hash_file) != source["sha256"]:
            raise ArtifactError(f"Host staging source hash mismatch: {source['path']}.")


def verify_host_staging(artifact, descriptor, sections_by_name, *, verify_payload=True):
    sections = {
        name: section for name, section in sections_by_name.items()
        if section.kind == HOST_STAGING_SOURCE_KIND or name.startswith("host_staging.")
    }
    if descriptor is None:
        if sections:
            raise ArtifactError("Unexpected host staging source sections without a descriptor.")
        return
    _validate_descriptor(descriptor)
    sources = descriptor["sources"]
    if set(sections) != {f"host_staging.source.{i}" for i in range(len(sources))}:
        raise ArtifactError("Host staging source sections do not match the descriptor.")
    for index, source in enumerate(sources):
        section = sections[f"host_staging.source.{index}"]
        if (
            "external_path" in source
            or source.get("path") != f"assets/host_tables/{index:04d}.bin"
            or section.kind != HOST_STAGING_SOURCE_KIND
            or (source["path"], source["nbytes"], source.get("sha256"))
            != (section.path, section.nbytes, section.sha256)
        ):
            raise ArtifactError("Host staging source does not match its artifact section.")
    if verify_payload:
        verify_host_staging_payload(artifact, sources)


__all__ = [
    "HOST_STAGING_SCHEMA",
    "HOST_STAGING_SOURCE_KIND",
    "_object_list",
    "_validate_descriptor",
    "verify_host_staging",
    "verify_host_staging_abi",
    "verify_host_staging_payload",
]
