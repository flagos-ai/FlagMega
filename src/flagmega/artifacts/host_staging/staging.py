# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Package the byte ranges needed for host-staged n-gram lookup."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from flagmega.abi.package.package_plan import plain_package_value
from flagmega.artifacts.core.manifest import record_section
from flagmega.artifacts.core.verification import remember_snapshot_digest, verified_source_digest
from flagmega.artifacts.host_staging.q8_0 import snapshot_q8_0_table
from flagmega.artifacts.host_staging.validation import (
    HOST_STAGING_SCHEMA,
    HOST_STAGING_SOURCE_KIND,
    _object_list,
    _validate_descriptor,
    verify_host_staging,
    verify_host_staging_abi,
    verify_host_staging_payload,
)
from flagmega.errors import ArtifactError
from flagmega.io.checkpoint_storage import CheckpointStorage
from flagmega.io.file_integrity import clone_file, file_identity, hash_file
from flagmega.ir.schemas.host_staging import HOST_STAGING_DIMENSIONS as _DIMENSIONS
from flagmega.ir.schemas.host_staging import host_staging_state_count
from flagmega.ir.schemas.host_staging import host_staging_table_indices as _table_indices


def _generic_tables(metadata, state_count):
    """Read the descriptor-shaped IR metadata, with paths to checkpoint sources."""
    if not isinstance(metadata, Mapping):
        raise ArtifactError("Host staging metadata must be an object.")
    metadata = plain_package_value(metadata)
    paths = []
    for source in _object_list(metadata.get("sources"), "metadata sources"):
        path = source.get("path")
        if not isinstance(path, (str, Path)) or not path:
            raise ArtifactError("Host staging metadata source needs a checkpoint path.")
        paths.append(Path(path).resolve())
    tables = []
    embedding = dict(metadata["token_embedding"]) if "token_embedding" in metadata else None
    values = metadata.get("tables")
    if values or embedding is None:
        values = _object_list(values, "metadata tables")
    for index, table in enumerate(values):
        tables.append({
            **_table_indices(index, state_count), **table,
            "shards": [dict(shard) for shard in _object_list(table.get("shards"), "table shards")],
        })
    config = {name: metadata.get(name, 0 if not tables and name not in _DIMENSIONS[:2] else None)
              for name in _DIMENSIONS}
    if state_count != 3:
        config["state_count"] = state_count
    return config, paths, tables, embedding


def _descriptor(config, sources, tables, embedding=None):
    return {
        "schema": HOST_STAGING_SCHEMA, **config, "sources": sources, "tables": tables,
        **({"token_embedding": embedding} if embedding is not None else {}),
    }


def _pack_q8_0_host_staging(module, checkpoint, destination, directory, config, paths, tables, embedding):
    sources, sections = [], []

    def snapshot(records, width, rows, name, *, fp8=False):
        index = len(sources)
        target = directory / f"{index:04d}.bin"
        row_bytes = width // 32 * 34
        nbytes = rows * row_bytes
        if width <= 0 or width % 32:
            raise ArtifactError("Q8_0 host staging requires complete K32 blocks per row.")
        digest = snapshot_q8_0_table(checkpoint, paths, records, width, nbytes, name, target, fp8=fp8)
        sources.append({"path": target.relative_to(destination).as_posix(), "nbytes": nbytes, "sha256": digest})
        sections.append(record_section(
            destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
            known_sha256=digest, known_nbytes=nbytes,
        ))
        return {"source": index, "offset": 0, "nbytes": nbytes}, row_bytes

    if embedding is None:
        raise ArtifactError("Q8_0 host table staging requires a host token embedding.")
    span, row_bytes = snapshot([embedding], embedding["host_shape"][1], config["vocab_size"], "token_embd_q8_0.bin")
    embedding.update(span, encoding="q8_0", block_size=32, row_bytes=row_bytes)
    for index, table in enumerate(tables):
        if table.get("source_dtype") != "float8_e4m3fn":
            raise ArtifactError("Q8_0 host table staging requires FP8 checkpoint PLE tables.")
        rows = table["shards"][-1]["row_end"]
        suffix = f"_{index}" if index else ""
        span, row_bytes = snapshot(table["shards"], table["row_bytes"], rows, f"ple_ngram_q8_0{suffix}.bin", fp8=True)
        table.update(
            encoding="q8_0", block_size=32, row_bytes=row_bytes, source_dtype="q8_0",
            shards=[{**span, "row_end": rows}],
        )
    descriptor = _descriptor(config, sources, tables, embedding)
    _validate_descriptor(descriptor)
    verify_host_staging_abi(module, descriptor)
    return descriptor, sections


def _pack_gguf_host_staging(module, destination, directory, config, paths, tables, embedding):
    """Extract only the referenced GGUF embedding/PLE byte slices into self-contained host_tables/*.bin."""
    chunk_bytes = 8 * 1024 * 1024
    sources, sections = [], []

    def copy_spans(spans):
        index = len(sources)
        target = directory / f"{index:04d}.bin"
        hasher = hashlib.sha256()
        total = 0
        with TemporaryDirectory(prefix=".host-gguf-", dir=directory) as tmp:
            staged = Path(tmp) / target.name
            with staged.open("wb") as out:
                for span in spans:
                    src_idx = span.get("source")
                    if type(src_idx) is not int or not 0 <= src_idx < len(paths):
                        raise ArtifactError("Host staging source is out of bounds.")
                    src_path = paths[src_idx]
                    remaining = int(span["nbytes"])
                    with src_path.open("rb") as inp:
                        inp.seek(int(span["offset"]))
                        while remaining > 0:
                            data = inp.read(min(chunk_bytes, remaining))
                            if not data:
                                raise ArtifactError(f"Unexpected EOF while staging host table from {src_path}.")
                            out.write(data)
                            hasher.update(data)
                            remaining -= len(data)
                            total += len(data)
                out.flush()
                os.fsync(out.fileno())
            os.replace(staged, target)
        digest = hasher.hexdigest()
        rel = f"assets/host_tables/{target.name}"
        sources.append({"path": rel, "nbytes": total, "sha256": digest})
        remember_snapshot_digest(target, digest, file_identity(target))
        sections.append(record_section(
            destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
            known_sha256=digest, known_nbytes=total,
        ))
        return {"source": index, "offset": 0, "nbytes": total}

    if embedding is not None:
        embedding.update(copy_spans([embedding]))
    for table in tables:
        shards = table["shards"]
        if any("weight_scale" in shard for shard in shards):
            for shard in shards:
                scale = shard.get("weight_scale")
                shard.update(copy_spans([shard]))
                if scale is not None:
                    shard["weight_scale"] = {**scale, **copy_spans([scale])}
        else:
            span = copy_spans(shards)
            table["shards"] = [{**span, "row_end": shards[-1]["row_end"]}]
    descriptor = _descriptor(config, sources, tables, embedding)
    _validate_descriptor(descriptor)
    verify_host_staging_abi(module, descriptor)
    return descriptor, sections


def pack_host_staging(module, checkpoint: CheckpointStorage, destination, *, require_reflink=False):
    generic = module.metadata.get("host_staging_tables")
    if generic is None:
        return None, []
    config, paths, tables, embedding = _generic_tables(generic, host_staging_state_count(module.metadata))
    destination = Path(destination)
    directory = destination / "assets" / "host_tables"
    directory.mkdir(parents=True, exist_ok=True)
    if module.metadata.get("host_table_storage") == "q8_0":
        return _pack_q8_0_host_staging(module, checkpoint, destination, directory, config, paths, tables, embedding)
    pack_spans = all(path.suffix.lower() == ".gguf" for path in paths)
    if (
        pack_spans
        or (embedding is not None and (embedding.get("encoding") == "gguf" or "ggml_type" in embedding))
        or any(table.get("encoding") == "gguf" or "ggml_type" in table for table in tables)
    ):
        return _pack_gguf_host_staging(module, destination, directory, config, paths, tables, embedding)

    unique_paths = sorted(set(paths))
    source_indices = {path: index for index, path in enumerate(unique_paths)}
    spans = [] if embedding is None else [embedding]
    for table in tables:
        for shard in table["shards"]:
            spans.append(shard)
            if "weight_scale" in shard:
                shard["weight_scale"] = dict(shard["weight_scale"])
                spans.append(shard["weight_scale"])
    for record in spans:
        index = record.get("source")
        if type(index) is not int or not 0 <= index < len(paths):
            raise ArtifactError("Host staging source is out of bounds.")
        record["source"] = source_indices[paths[index]]

    sources, sections = [], []
    with TemporaryDirectory(prefix=".host-table-snapshots-", dir=directory) as temporary:
        staging = Path(temporary)
        snapshots = []
        for index, source in enumerate(unique_paths):
            before = file_identity(source)
            digest = checkpoint.source_file_digest(source)
            target = directory / f"{index:04d}.bin"
            existing = file_identity(target) if not require_reflink and target.is_file() else None
            if (
                existing is not None
                and existing[2] == before[2]
                and verified_source_digest(target, digest, hash_file) == digest
            ):
                snapshot, identity = target, existing
            else:
                snapshot = staging / target.name
                clone_file(source, snapshot, require_reflink=require_reflink)
                identity = file_identity(snapshot)
            if file_identity(source) != before:
                raise ArtifactError(f"Source {source} changed while snapshotting host staging data.")
            sources.append({"path": f"assets/host_tables/{target.name}", "nbytes": before[2], "sha256": digest})
            snapshots.append((snapshot, identity))

        descriptor = _descriptor(config, sources, tables, embedding)
        _validate_descriptor(descriptor)
        verify_host_staging_abi(module, descriptor)
        for index, (source, (snapshot, identity)) in enumerate(zip(sources, snapshots, strict=True)):
            target = destination / source["path"]
            if snapshot != target:
                os.replace(snapshot, target)
            relocated = file_identity(target)
            if relocated != identity if snapshot == target else relocated[:4] != identity[:4]:
                raise ArtifactError(f"Host staging source snapshot changed while publishing: {target}.")
            remember_snapshot_digest(target, source["sha256"], relocated)
            sections.append(record_section(
                destination, target, name=f"host_staging.source.{index}", kind=HOST_STAGING_SOURCE_KIND,
                known_sha256=source["sha256"], known_nbytes=source["nbytes"],
            ))
    return descriptor, sections


__all__ = [
    "HOST_STAGING_SCHEMA",
    "HOST_STAGING_SOURCE_KIND",
    "pack_host_staging",
    "verify_host_staging",
    "verify_host_staging_abi",
    "verify_host_staging_payload",
]
