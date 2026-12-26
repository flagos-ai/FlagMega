# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read readonly indexes and verify image and segment digests."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from flagmega.artifacts.readonly.rdata_index import (
    _HASH_CHUNK_BYTES,
    _SUPPORTED_RDATA_INDEX_SCHEMAS,
    RDATA_CHUNK_DIGEST_KIND,
    RDATA_INDEX_SCHEMA,
    RDATA_INDEX_SCHEMA_V3,
    RDATA_SEGMENT_DIGEST_KIND,
)
from flagmega.artifacts.readonly.rdata_validation import _verify_module_contract
from flagmega.artifacts.source_layout import (
    SOURCE_LAYOUT_SCHEMA,
    validate_source_layout,
)
from flagmega.errors import ArtifactError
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
from flagmega.ir import IRModule


def read_rdata_index(path: str | Path) -> dict[str, object]:
    """Read an rdata index's metadata without hashing the image.

    Callers that must know ``chip_count`` before choosing a verification scope
    need the metadata first; the bytes are still verified afterwards.
    """

    index_path = Path(path) / "rdata.index.json"
    if not index_path.is_file():
        raise ArtifactError(f"Rdata index is missing: {index_path}.")
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"Cannot read rdata index {index_path}: {error}.") from error
    if not isinstance(index, dict):
        raise ArtifactError("Rdata index must be a JSON object.")
    if index.get("schema") not in _SUPPORTED_RDATA_INDEX_SCHEMAS:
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
    """Verify a packed rdata image, optionally only the caller's chip segment.

    ``segment`` narrows verification to the bytes that one launch chip maps.
    This is a scope reduction, not a weaker check: that segment's digest and
    every index entry landing inside it are still verified. Ranks are each
    responsible for their own segment, so the union over a launch still covers
    the whole image exactly once instead of ``chip_count`` times per rank.

    ``verify_image_bytes=False`` checks the index, its internal consistency and
    the module contract, and defers only the payload digest to the caller that
    maps those bytes.  It exists so one process hashes the payload once instead
    of once per layer that happens to inspect the artifact; the mapping caller
    must still verify before use.

    ``reuse_source_proofs=True`` lets a runtime reuse a host-local digest proof
    for the exact unchanged source-snapshot file version. Unknown or changed
    versions are hashed before use; physical image chunks still receive their
    normal byte audit. Explicit artifact audits keep the default fresh hashes.
    """

    if segment is not None and not verify_image_bytes:
        raise ArtifactError(
            "Rdata verification cannot both target a chip segment and defer the "
            "payload digest."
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
            _verify_segment_hashes(image, index, [] if segment_format else ranges,
                                   segment, segment_nbytes, chip_count)
    if module is not None:
        _verify_module_contract(module, index, entries)
    if index.get("schema") == SOURCE_LAYOUT_SCHEMA:
        validate_source_layout(root, index, module, segment=segment, verify_bytes=verify_image_bytes,
                               reuse_source_proofs=reuse_source_proofs)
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

def _verify_segment_hashes(
    image: Path,
    index: Mapping[str, object],
    ranges: list[tuple[int, int, str, str]],
    segment: int,
    segment_nbytes: int,
    chip_count: int,
) -> None:
    """Verify one chip segment's digest and the entries it contains.

    Entry offsets in the index are already segment-relative, so the same ranges
    apply unchanged once the stream is windowed onto this segment.
    """

    if segment < 0 or segment >= chip_count:
        raise ArtifactError(
            f"Rdata segment {segment} is outside the chip range [0, {chip_count})."
        )
    digests = index.get("segment_sha256")
    if not isinstance(digests, list) or len(digests) != chip_count:
        raise ArtifactError(
            "Rdata index does not publish one digest per chip segment; "
            "repack the artifact to verify a single segment."
        )
    # An entry digest is the first component of chip 0 (see
    # ``_write_chip_sharded_buffer``), so it describes segment 0 only; another
    # segment holds that buffer's other shard, which the index does not digest
    # separately.  The segment digest covers every byte of the segment, which is
    # a superset of its entry ranges, so byte coverage stays complete either
    # way; entry digests additionally attribute a mismatch to one buffer, and
    # are checked wherever they apply.
    entry_ranges = ranges if segment == 0 else []
    window = _FileWindow(image, segment * segment_nbytes, segment_nbytes)
    _verify_image_hashes(window, str(digests[segment]), entry_ranges)

class _FileWindow:
    """Expose a byte range of a file as if it were the complete file.

    ``_verify_image_hashes`` already streams with bounded memory and hashes
    indexed ranges; scoping it to a segment only requires that it see that
    segment's bytes and nothing else.
    """

    def __init__(self, path: Path, offset: int, nbytes: int) -> None:
        self._path = path
        self._offset = offset
        self._nbytes = nbytes
        self.name = path.name

    def open(self, mode: str):
        stream = self._path.open(mode)
        try:
            stream.seek(self._offset)
        except BaseException:
            stream.close()
            raise
        return _BoundedStream(stream, self._nbytes)

class _BoundedStream:
    """A read-only stream that stops at a fixed number of bytes."""

    def __init__(self, stream, nbytes: int) -> None:
        self._stream = stream
        self._remaining = nbytes

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        count = self._remaining if size is None or size < 0 else min(size, self._remaining)
        chunk = self._stream.read(count)
        self._remaining -= len(chunk)
        return chunk

    def close(self) -> None:
        self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

def _segment_content_digest(index: Mapping[str, object]) -> str:
    """Identify payload content from its complete ordered segment coverage.

    v3 hashes each payload byte once. Its multi-chip image identity is SHA-256
    of this domain-separated segment table, rather than SHA-256 of the raw
    image; ``digest_kind`` makes that distinction explicit to readers.
    """
    count = int(index["chip_count"])
    digests = index.get("segment_sha256")
    if (not isinstance(digests, list) or len(digests) != count
            or any(not isinstance(value, str) or len(value) != 64
                   or any(char not in "0123456789abcdef" for char in value) for value in digests)):
        raise ArtifactError("Rdata index must publish one valid digest per chip segment.")
    chunk_format = index.get("schema") == RDATA_INDEX_SCHEMA
    expected_kind = RDATA_CHUNK_DIGEST_KIND if chunk_format else (RDATA_SEGMENT_DIGEST_KIND if count > 1 else "sha256")
    if index.get("digest_kind") != expected_kind:
        raise ArtifactError("Rdata digest kind does not match its chip segment geometry.")
    if chunk_format:
        chunks = index.get("segment_chunks")
        if not isinstance(chunks, list) or len(chunks) != count:
            raise ArtifactError("Rdata index must publish one chunk table per chip segment.")
        if [_chunk_segment_digest(table, int(index["segment_nbytes"])) for table in chunks] != digests:
            raise ArtifactError("Rdata segment digest does not match its chunk table.")
    if count == 1 and not chunk_format:
        return digests[0]
    table = {
        "domain": "flagmega.rdata-segments/v2" if chunk_format else "flagmega.rdata-segments/v1",
        "chip_count": count,
        "segment_nbytes": int(index["segment_nbytes"]),
        "segment_sha256": digests,
    }
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _chunk_segment_digest(chunks, segment_nbytes):
    if not isinstance(chunks, list):
        raise ArtifactError("Rdata segment chunk table must be a list.")
    cursor = 0
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ArtifactError("Rdata segment chunk must be an object.")
        start, count, digest = chunk.get("offset"), chunk.get("nbytes"), chunk.get("sha256")
        if (type(start) is not int or type(count) is not int or start != cursor or count <= 0
                or not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ArtifactError("Rdata chunk table has invalid geometry or digest.")
        cursor += count
        if cursor > segment_nbytes:
            raise ArtifactError("Rdata chunk table exceeds its chip segment.")
    if cursor != segment_nbytes:
        raise ArtifactError("Rdata chunk table does not cover its complete chip segment.")
    table = {"domain": "flagmega.rdata-chunks/v1", "segment_nbytes": segment_nbytes, "chunks": chunks}
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def _verify_chunk_hashes(image, index, segment):
    count = int(index["chip_count"])
    if segment is not None and (segment < 0 or segment >= count):
        raise ArtifactError(f"Rdata segment {segment} is outside the chip range [0, {count}).")
    selected = range(count) if segment is None else (segment,)
    size = int(index["segment_nbytes"])
    windows = ((chip * size + chunk["offset"], chunk["nbytes"], chunk["sha256"])
               for chip in selected for chunk in index["segment_chunks"][chip])

    def verify(window):
        start, nbytes, digest = window
        if _stream_digest(_FileWindow(image, start, nbytes)) != digest:
            raise ArtifactError(f"Rdata image hash does not match its chunk at byte {start}.")

    with ThreadPoolExecutor(max_workers=min(32, os.cpu_count() or 1),
                            thread_name_prefix="flagmega-rdata-audit") as worker:
        for _ in worker.map(verify, windows):
            pass

def _stream_digest(image) -> str:
    hasher = hashlib.sha256()
    with image.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()

def _segment_digests(
    image: Path,
    segment_nbytes: int,
    chip_count: int,
) -> list[str]:
    """Hash disjoint chip windows once, with bounded memory per worker."""
    windows = tuple(_FileWindow(image, chip * segment_nbytes, segment_nbytes) for chip in range(chip_count))
    if chip_count == 1:
        return [_stream_digest(windows[0])]
    with ThreadPoolExecutor(max_workers=min(chip_count, os.cpu_count() or 1),
                            thread_name_prefix="flagmega-rdata-segment") as worker:
        return list(worker.map(_stream_digest, windows))

def _verify_image_hashes(
    image: Path,
    expected_image_hash: str,
    ranges: list[tuple[int, int, str, str]],
) -> None:
    """Hash a potentially multi-gigabyte rdata image without materializing it.

    Runtime loading already uses ``torch.from_file`` after verification.  The
    verifier must preserve that bounded-memory contract: ``Path.read_bytes``
    made peak host memory proportional to the complete model and also copied
    every entry slice before hashing it. One sequential read supplies two
    independent digest chains: a worker updates the whole-image hash while
    this thread updates indexed ranges over the same immutable bytes. Join
    each chunk before the next read, bounding queued payloads and propagating
    worker failures before verification can succeed.
    """

    image_hasher = hashlib.sha256()
    entry_hashers = [hashlib.sha256() for _ in ranges]
    position = 0
    first_active = 0
    with image.open("rb") as stream, ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="flagmega-rdata"
    ) as worker:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            image_update = worker.submit(image_hasher.update, chunk)
            chunk_end = position + len(chunk)
            while (
                first_active < len(ranges)
                and ranges[first_active][1] <= position
            ):
                first_active += 1
            index = first_active
            view = memoryview(chunk)
            while index < len(ranges) and ranges[index][0] < chunk_end:
                start, end, _, _ = ranges[index]
                overlap_start = max(start, position) - position
                overlap_end = min(end, chunk_end) - position
                if overlap_start < overlap_end:
                    entry_hashers[index].update(view[overlap_start:overlap_end])
                index += 1
            image_update.result()
            position = chunk_end

    if image_hasher.hexdigest() != expected_image_hash:
        raise ArtifactError("Rdata image hash does not match its index.")
    for hasher, (_, _, weight_key, expected_hash) in zip(
        entry_hashers, ranges, strict=True
    ):
        if hasher.hexdigest() != expected_hash:
            raise ArtifactError(
                f"Rdata entry {weight_key!r} hash does not match."
            )
