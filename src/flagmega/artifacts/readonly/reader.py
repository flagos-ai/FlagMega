# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read readonly indexes, verify image digests, and register composite section verifiers."""

from __future__ import annotations

import json
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path
from typing import Any

from flagmega.abi.package.readonly_contract import (
    RDATA_COMPOSITE_DIGEST_KINDS,
    RDATA_INDEX_SCHEMA,
    RDATA_INDEX_SCHEMA_V3,
    SOURCE_LAYOUT_DIGEST,
    SOURCE_LAYOUT_SCHEMA,
    SUPPORTED_RDATA_INDEX_SCHEMAS,
)
from flagmega.artifacts.core.registry import SectionVerifierRegistry
from flagmega.artifacts.readonly.digests import (
    _segment_content_digest,
    _segment_digests,
    _verify_chunk_hashes,
    _verify_image_hashes,
    _verify_segment_hashes,
)
from flagmega.artifacts.readonly.source_index import validate_source_layout
from flagmega.artifacts.readonly.validation import _verify_module_contract
from flagmega.errors import ArtifactError
from flagmega.ir import IRModule


def read_rdata_index(path: str | Path) -> dict[str, object]:
    """Read an rdata index's metadata without hashing the image."""
    index_path = Path(path) / "rdata.index.json"
    if not index_path.is_file():
        raise ArtifactError(f"Rdata index is missing: {index_path}.")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"Cannot read rdata index {index_path}: {error}.") from error
    if not isinstance(index, dict):
        raise ArtifactError("Rdata index must be a JSON object.")
    if index.get("schema") not in SUPPORTED_RDATA_INDEX_SCHEMAS:
        raise ArtifactError(f"Unsupported rdata index schema {index.get('schema')!r}.")
    return index


def verify_rdata(
    path: str | Path,
    *,
    module: IRModule | None = None,
    segment: int | None = None,
    verify_image_bytes: bool = True,
    reuse_source_proofs: bool = False,
) -> dict[str, object]:
    """Verify a packed rdata image, optionally only the caller's chip segment."""
    if segment is not None and not verify_image_bytes:
        raise ArtifactError(
            "Rdata verification cannot both target a chip segment and defer the payload digest."
        )
    root = Path(path)
    index = read_rdata_index(root)
    image_name = str(index.get("image", ""))
    if not image_name or Path(image_name).is_absolute() or ".." in Path(image_name).parts:
        raise ArtifactError(f"Rdata image must be a safe relative path, got {image_name!r}.")
    image = root / image_name
    if not image.is_file():
        raise ArtifactError(f"Rdata image is missing: {image}.")
    image_nbytes = image.stat().st_size
    chip_count = int(index.get("chip_count", 1))
    segment_nbytes = int(index.get("segment_nbytes", index.get("nbytes", -1)))
    if chip_count <= 0 or segment_nbytes < 0:
        raise ArtifactError("Rdata chip segment metadata is invalid.")
    if image_nbytes != int(index.get("nbytes", -1)) or image_nbytes != segment_nbytes * chip_count:
        raise ArtifactError("Rdata image size does not match its index.")
    segment_format = index.get("schema") in {RDATA_INDEX_SCHEMA, RDATA_INDEX_SCHEMA_V3}
    if segment_format and index.get("sha256") != _segment_content_digest(index):
        raise ArtifactError("Rdata content digest does not match its chip segment metadata.")
    entries, ranges = _verify_rdata_index_entries(index, segment_nbytes)
    if verify_image_bytes and index.get("schema") != SOURCE_LAYOUT_SCHEMA:
        if index.get("schema") == RDATA_INDEX_SCHEMA:
            _verify_chunk_hashes(image, index, segment)
        elif segment_format and segment is None:
            if _segment_digests(image, segment_nbytes, chip_count) != index["segment_sha256"]:
                raise ArtifactError("Rdata image hash does not match its chip segment index.")
        elif segment is None:
            _verify_image_hashes(image, str(index.get("sha256", "")), ranges)
        else:
            _verify_segment_hashes(
                image, index, [] if segment_format else ranges, segment, segment_nbytes, chip_count,
            )
    if module is not None:
        _verify_module_contract(module, index, entries)
    if index.get("schema") == SOURCE_LAYOUT_SCHEMA:
        validate_source_layout(
            root, index, module, segment=segment, verify_bytes=verify_image_bytes,
            reuse_source_proofs=reuse_source_proofs,
        )
    return index


def _verify_rdata_index_entries(index, segment_nbytes):
    entries = index.get("entries")
    if not isinstance(entries, list):
        raise ArtifactError("Rdata index entries must be a list.")
    ranges = []
    buffer_ids: set[str] = set()
    weight_keys: set[str] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ArtifactError("Rdata entry must be an object.")
        try:
            buffer_id = str(entry["buffer"])
            weight_key = str(entry["key"])
            start = int(entry["offset"])
            nbytes = int(entry["nbytes"])
        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactError(f"Malformed rdata entry: {error}.") from error
        if not buffer_id or buffer_id in buffer_ids:
            raise ArtifactError(f"Rdata buffer id {buffer_id!r} is empty or duplicated.")
        if not weight_key or weight_key in weight_keys:
            raise ArtifactError(f"Rdata weight key {weight_key!r} is empty or duplicated.")
        buffer_ids.add(buffer_id)
        weight_keys.add(weight_key)
        end = start + nbytes
        if start < 0 or end > segment_nbytes:
            raise ArtifactError(f"Rdata entry {weight_key!r} is out of bounds.")
        ranges.append((start, end, weight_key, str(entry.get("sha256", ""))))
    ranges.sort()
    for lhs, rhs in pairwise(ranges):
        if lhs[1] > rhs[0]:
            raise ArtifactError(f"Rdata entries {lhs[2]!r} and {rhs[2]!r} overlap.")
    return entries, ranges


def _verify_rdata_section(path: Path, section: Any) -> None:
    index = verify_rdata(path.parent)
    if (
        index.get("digest_kind") not in RDATA_COMPOSITE_DIGEST_KINDS
        or ((index.get("digest_kind") == SOURCE_LAYOUT_DIGEST) != (section.kind == "rdata.image/v3"))
        or (path.parent / str(index["image"])).resolve() != path.resolve()
        or index["sha256"] != section.sha256
        or index["nbytes"] != section.nbytes
    ):
        raise ArtifactError(f"Artifact section {section.name!r} digest does not match its chip index.")


def register_section_verifiers(registry: SectionVerifierRegistry) -> None:
    """Register composite digest verifiers for ``rdata.image/v2`` and ``rdata.image/v3``."""
    registry.register("rdata.image/v2", _verify_rdata_section)
    registry.register("rdata.image/v3", _verify_rdata_section)


__all__ = [
    "read_rdata_index",
    "register_section_verifiers",
    "verify_rdata",
]
