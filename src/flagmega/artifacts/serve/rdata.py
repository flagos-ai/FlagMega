# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Materialize and slice the readonly data shared by serving programs."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from math import prod
from pathlib import Path
from typing import Any

from flagmega.abi.package.readonly_contract import SOURCE_LAYOUT_DIGEST, SOURCE_LAYOUT_SCHEMA
from flagmega.artifacts.core.files import link_or_copy
from flagmega.artifacts.core.manifest import hash_file, resolve_artifact_path
from flagmega.artifacts.readonly.reader import read_rdata_index, verify_rdata
from flagmega.artifacts.readonly.source_index import component_layouts
from flagmega.artifacts.serve.manifest import _COPY_CHUNK_BYTES
from flagmega.errors import ArtifactError
from flagmega.ir import verify_buffer_plan


def _byte_addresses(program: Mapping[str, Any], shape: Sequence[int], maps: Sequence[Any], start: int, count: int):
    import numpy as np

    local = np.arange(start, start + count, dtype=np.int64)
    flat = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=np.bool_)
    for axis, capacity in enumerate(shape):
        coord = local // prod(shape[axis + 1:]) % capacity
        if axis < len(maps):
            active, stages = maps[axis]
            valid &= coord < active
            for index, block, shards, cap in stages:
                coord = (
                    coord + index * cap
                    if block == 0
                    else (coord // block) * (shards * block) + index * block + coord % block
                )
        flat += coord * prod(program["shape"][axis + 1:])
    for transform in program["transforms"]:
        t_shape = transform["shape"]
        flat = sum(
            (flat // prod(t_shape[axis + 1:]) % capacity) * transform["source_strides"][axis]
            for axis, capacity in enumerate(t_shape)
        )
    concat = program["concat_shape"]
    axis = program["axis"]
    trailing = prod(concat[axis + 1:])
    axis_coord = flat // trailing % concat[axis]
    prefix = np.concatenate(([0], np.cumsum([operand["extent"] for operand in program["operands"]])))
    child = np.searchsorted(prefix, axis_coord, side="right") - 1
    extent = np.diff(prefix)[child]
    address = ((flat // (concat[axis] * trailing)) * extent + axis_coord - prefix[child]) * trailing + flat % trailing
    return child, address, valid


def materialize_dense_rdata(
    src_assets: Path,
    dst_rdata_path: Path,
    module: Any,
    *,
    chip: int = 0,
    trust_verified: bool = False,
) -> dict[str, Any]:
    """Bake rdata physical chunks and all assets/sources/ programs into one flat dense rdata.bin."""
    import numpy as np

    index = read_rdata_index(src_assets)
    dst_rdata_path.parent.mkdir(parents=True, exist_ok=True)
    digest_kind = str(index.get("digest_kind") or "sha256")
    segment_nbytes = int(index.get("segment_nbytes", index["nbytes"]))

    if digest_kind != SOURCE_LAYOUT_DIGEST:
        if not trust_verified:
            verify_rdata(src_assets, verify_image_bytes=True)
        src_image = resolve_artifact_path(src_assets, str(index["image"]))
        start = chip * segment_nbytes
        if start == 0 and int(index.get("chip_count", 1)) == 1 and src_image.stat().st_size == segment_nbytes:
            link_or_copy(src_image, dst_rdata_path)
            seg_shas = index.get("segment_sha256")
            known_sha = (
                seg_shas[0]
                if isinstance(seg_shas, list) and seg_shas and isinstance(seg_shas[0], str)
                else index.get("sha256")
            )
            digest = (
                str(known_sha)
                if trust_verified and isinstance(known_sha, str) and len(known_sha) == 64
                else hash_file(dst_rdata_path)
            )
            return {
                "dense_image": "assets/rdata.bin",
                "segment_nbytes": segment_nbytes,
                "nbytes": segment_nbytes,
                "sha256": digest,
            }
        hasher = hashlib.sha256()
        with src_image.open("rb") as reader, dst_rdata_path.open("wb") as writer:
            reader.seek(start)
            remaining = segment_nbytes
            while remaining > 0:
                chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
                if not chunk:
                    raise ArtifactError("Truncated rdata image while materializing dense serve rdata.")
                writer.write(chunk)
                hasher.update(chunk)
                remaining -= len(chunk)
        return {
            "dense_image": "assets/rdata.bin",
            "segment_nbytes": segment_nbytes,
            "nbytes": segment_nbytes,
            "sha256": hasher.hexdigest(),
        }

    buffers = verify_buffer_plan(module).buffer_map
    src_image = resolve_artifact_path(src_assets, str(index["image"]))
    sources = [
        np.memmap(resolve_artifact_path(src_assets, str(src["path"])), dtype=np.uint8, mode="r")
        for src in index.get("sources", ())
    ]
    try:
        with dst_rdata_path.open("wb") as writer:
            writer.truncate(segment_nbytes)
        with dst_rdata_path.open("r+b") as writer, src_image.open("rb") as reader:
            for chunk in index["segment_chunks"][chip]:
                if chunk.get("zero"):
                    continue
                offset = int(chunk["offset"])
                count = int(chunk["nbytes"])
                src_off = chip * segment_nbytes + offset
                reader.seek(src_off)
                writer.seek(offset)
                remaining = count
                while remaining > 0:
                    data = reader.read(min(_COPY_CHUNK_BYTES, remaining))
                    if not data:
                        raise ArtifactError("Truncated source-composed rdata chunk.")
                    writer.write(data)
                    remaining -= len(data)
            for program in index.get("programs", ()):
                for offset, shape, maps in component_layouts(buffers[program["buffer"]], chip):
                    total = prod(shape)
                    for start in range(0, total, 1024 * 1024):
                        count = min(1024 * 1024, total - start)
                        child, addresses, valid = _byte_addresses(program, shape, maps, start, count)
                        piece = np.zeros(count, dtype=np.uint8)
                        for i, operand in enumerate(program["operands"]):
                            selected = valid & (child == i)
                            piece[selected] = sources[operand["source"]][operand["offset"] + addresses[selected]]
                        writer.seek(offset + start)
                        writer.write(piece.tobytes())
    finally:
        for mm in sources:
            mm._mmap.close()

    digest = hash_file(dst_rdata_path)
    return {
        "dense_image": "assets/rdata.bin",
        "segment_nbytes": segment_nbytes,
        "nbytes": segment_nbytes,
        "sha256": digest,
    }


def _common_leading_rdata_bytes(indices: Sequence[Mapping[str, Any]], *, granularity: int = 2 << 20) -> int:
    runs = [sorted((int(entry["offset"]), int(entry["nbytes"])) for entry in index["entries"]) for index in indices]
    end = 0
    for entries in zip(*runs, strict=False):
        if len(set(entries)) != 1:
            break
        end = entries[0][0] + entries[0][1]
    return end // granularity * granularity


def _copy_slice_and_hash(src: Path, dst: Path, start: int, nbytes: int) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    with src.open("rb") as reader, dst.open("wb") as writer:
        reader.seek(start)
        remaining = nbytes
        while remaining > 0:
            chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise ArtifactError(f"Truncated readonly image read from {src}.")
            writer.write(chunk)
            hasher.update(chunk)
            remaining -= len(chunk)
    return hasher.hexdigest()


def _hash_slice(src: Path, start: int, nbytes: int) -> str:
    hasher = hashlib.sha256()
    with src.open("rb") as reader:
        reader.seek(start)
        remaining = nbytes
        while remaining > 0:
            chunk = reader.read(min(_COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise ArtifactError(f"Truncated readonly image read from {src}.")
            hasher.update(chunk)
            remaining -= len(chunk)
    return hasher.hexdigest()


def _verify_source_rdata_for_split(
    prog_id: str,
    prog_src: Path,
    *,
    trust_verified: bool,
) -> Mapping[str, Any]:
    assets_dir = prog_src / "assets"
    index = read_rdata_index(assets_dir)
    if int(index.get("chip_count", 1)) != 1:
        raise ArtifactError(
            f"Program {prog_id!r} uses multi-chip rdata (chip_count={index.get('chip_count')}), "
            "which is not supported for split C++ serve bundles."
        )
    digest_kind = str(index.get("digest_kind") or "sha256")
    if digest_kind == SOURCE_LAYOUT_DIGEST or index.get("schema") == SOURCE_LAYOUT_SCHEMA:
        raise ArtifactError(
            f"Program {prog_id!r} uses source-composed rdata layout ({SOURCE_LAYOUT_DIGEST}), "
            "which is not supported for split C++ serve bundles; materialize dense rdata first."
        )
    if not trust_verified:
        verify_rdata(assets_dir, verify_image_bytes=True)
    return index


__all__ = [
    "_common_leading_rdata_bytes",
    "_copy_slice_and_hash",
    "_hash_slice",
    "_verify_source_rdata_for_split",
    "materialize_dense_rdata",
]
