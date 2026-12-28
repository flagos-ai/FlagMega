# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Streaming SHA-256 verification for readonly image segments and chunks."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from flagmega.abi.package.readonly_contract import (
    RDATA_CHUNK_DIGEST_KIND,
    RDATA_INDEX_SCHEMA,
    RDATA_SEGMENT_DIGEST_KIND,
)
from flagmega.artifacts.readonly.index_helpers import _HASH_CHUNK_BYTES
from flagmega.errors import ArtifactError


class _FileWindow:
    """Expose a byte range of a file as if it were the complete file."""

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


def _stream_digest(image) -> str:
    hasher = hashlib.sha256()
    with image.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            hasher.update(chunk)
    return hasher.hexdigest()


def _segment_digests(image: Path, segment_nbytes: int, chip_count: int) -> list[str]:
    """Hash disjoint chip windows once, with bounded memory per worker."""
    windows = tuple(_FileWindow(image, chip * segment_nbytes, segment_nbytes) for chip in range(chip_count))
    if chip_count == 1:
        return [_stream_digest(windows[0])]
    with ThreadPoolExecutor(
        max_workers=min(chip_count, os.cpu_count() or 1),
        thread_name_prefix="flagmega-rdata-segment",
    ) as worker:
        return list(worker.map(_stream_digest, windows))


def _chunk_segment_digest(chunks, segment_nbytes: int) -> str:
    if not isinstance(chunks, list):
        raise ArtifactError("Rdata segment chunk table must be a list.")
    cursor = 0
    for chunk in chunks:
        if not isinstance(chunk, dict):
            raise ArtifactError("Rdata segment chunk must be an object.")
        start, count, digest_hex = chunk.get("offset"), chunk.get("nbytes"), chunk.get("sha256")
        if (
            type(start) is not int
            or type(count) is not int
            or start != cursor
            or count <= 0
            or not isinstance(digest_hex, str)
            or len(digest_hex) != 64
            or any(char not in "0123456789abcdef" for char in digest_hex)
        ):
            raise ArtifactError("Rdata chunk table has invalid geometry or digest.")
        cursor += count
        if cursor > segment_nbytes:
            raise ArtifactError("Rdata chunk table exceeds its chip segment.")
    if cursor != segment_nbytes:
        raise ArtifactError("Rdata chunk table does not cover its complete chip segment.")
    table = {"domain": "flagmega.rdata-chunks/v1", "segment_nbytes": segment_nbytes, "chunks": chunks}
    return hashlib.sha256(json.dumps(table, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _segment_content_digest(index: Mapping[str, object]) -> str:
    """Identify payload content from its complete ordered segment coverage."""
    count = int(index["chip_count"])
    digests = index.get("segment_sha256")
    if (
        not isinstance(digests, list)
        or len(digests) != count
        or any(
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
            for value in digests
        )
    ):
        raise ArtifactError("Rdata index must publish one valid digest per chip segment.")
    chunk_format = index.get("schema") == RDATA_INDEX_SCHEMA
    expected_kind = (
        RDATA_CHUNK_DIGEST_KIND if chunk_format else (RDATA_SEGMENT_DIGEST_KIND if count > 1 else "sha256")
    )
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


def _verify_chunk_hashes(image: Path, index: Mapping[str, object], segment: int | None) -> None:
    count = int(index["chip_count"])
    if segment is not None and (segment < 0 or segment >= count):
        raise ArtifactError(f"Rdata segment {segment} is outside the chip range [0, {count}).")
    selected = range(count) if segment is None else (segment,)
    size = int(index["segment_nbytes"])
    windows = (
        (chip * size + chunk["offset"], chunk["nbytes"], chunk["sha256"])
        for chip in selected
        for chunk in index["segment_chunks"][chip]
    )

    def verify(window):
        start, nbytes, digest_hex = window
        if _stream_digest(_FileWindow(image, start, nbytes)) != digest_hex:
            raise ArtifactError(f"Rdata image hash does not match its chunk at byte {start}.")

    with ThreadPoolExecutor(
        max_workers=min(32, os.cpu_count() or 1),
        thread_name_prefix="flagmega-rdata-audit",
    ) as worker:
        for _ in worker.map(verify, windows):
            pass


def _verify_image_hashes(
    image,
    expected_image_hash: str,
    ranges: list[tuple[int, int, str, str]],
) -> None:
    """Hash a potentially multi-gigabyte rdata image without materializing it."""
    image_hasher = hashlib.sha256()
    entry_hashers = [hashlib.sha256() for _ in ranges]
    position = 0
    first_active = 0
    with (
        image.open("rb") as stream,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="flagmega-rdata") as worker,
    ):
        while chunk := stream.read(_HASH_CHUNK_BYTES):
            image_update = worker.submit(image_hasher.update, chunk)
            chunk_end = position + len(chunk)
            while first_active < len(ranges) and ranges[first_active][1] <= position:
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
    for hasher, (_, _, weight_key, expected_hash) in zip(entry_hashers, ranges, strict=True):
        if hasher.hexdigest() != expected_hash:
            raise ArtifactError(f"Rdata entry {weight_key!r} hash does not match.")


def _verify_segment_hashes(
    image: Path,
    index: Mapping[str, object],
    ranges: list[tuple[int, int, str, str]],
    segment: int,
    segment_nbytes: int,
    chip_count: int,
) -> None:
    """Verify one chip segment's digest and the entries it contains."""
    if segment < 0 or segment >= chip_count:
        raise ArtifactError(f"Rdata segment {segment} is outside the chip range [0, {chip_count}).")
    digests = index.get("segment_sha256")
    if not isinstance(digests, list) or len(digests) != chip_count:
        raise ArtifactError(
            "Rdata index does not publish one digest per chip segment; "
            "repack the artifact to verify a single segment."
        )
    entry_ranges = ranges if segment == 0 else []
    window = _FileWindow(image, segment * segment_nbytes, segment_nbytes)
    _verify_image_hashes(window, str(digests[segment]), entry_ranges)


__all__ = [
    "_BoundedStream",
    "_FileWindow",
    "_chunk_segment_digest",
    "_segment_content_digest",
    "_segment_digests",
    "_stream_digest",
    "_verify_chunk_hashes",
    "_verify_image_hashes",
    "_verify_segment_hashes",
]
