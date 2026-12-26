# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate compiled GGML provider parts against their libraries."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError


def _check_library_chunk_tables(data: bytes, cuts: list[int], library_path: Path, manifest_path: Path) -> None:
    from flagmega.artifacts.serving.ggml_manifest import _FMR_CHUNK_TABLE_MAGIC, _FMR_CHUNK_TABLE_MAX, _U64_MAX

    magic_bytes = struct.pack("<Q", _FMR_CHUNK_TABLE_MAGIC)
    expected_chunks = len(cuts) - 1
    size = len(data)
    pos = 0
    while True:
        at = data.find(magic_bytes, pos)
        if at < 0 or at + 24 > size:
            break
        n_chunks = struct.unpack_from("<Q", data, at + 8)[0]
        word_count = 3 + 2 * n_chunks
        if n_chunks == 0 or n_chunks > _FMR_CHUNK_TABLE_MAX or (size - at) // 8 < word_count:
            pos = at + 1
            continue
        words = struct.unpack_from(f"<{word_count}Q", data, at)
        checksum = sum(words[:-1]) & _U64_MAX
        if words[-1] != ((~checksum) & _U64_MAX):
            pos = at + 1
            continue
        if n_chunks != expected_chunks:
            raise ArtifactError(
                f"Library {library_path.name!r} was built for {n_chunks} rdata chunks, "
                f"but {manifest_path} declares {expected_chunks}."
            )
        for idx in range(n_chunks):
            lo, hi = words[2 + 2 * idx], words[3 + 2 * idx]
            if lo != cuts[idx] or hi != cuts[idx + 1]:
                raise ArtifactError(
                    f"Library {library_path.name!r} chunk {idx} is [{lo}, {hi}), "
                    f"but {manifest_path} declares [{cuts[idx]}, {cuts[idx + 1]})."
                )
        pos = at + 8 * (word_count - 1)

@dataclass
class _PartManifestState:
    target: str | None = None
    artifact_version: str | None = None
    kv_layout: str | None = None
    block_count: int = 0
    capacity: int = 0
    library_name: str | None = None
    library_crc: int = 0
    library_bytes: int = 0
    rdata_bytes: int = 0
    cuts: list[int] | None = None
    weights: list[tuple[str, int, int, int]] | None = None
    derived_records: list[tuple[int, int, int]] | None = None
    programs: list[dict[str, Any]] | None = None

    def __post_init__(self) -> None:
        self.cuts = []
        self.weights = []
        self.derived_records = []
        self.programs = []

def _require_fields(parts: list[str], count: int, manifest_path: Path, line_no: int) -> None:
    if len(parts) != count:
        raise ArtifactError(
            f"{manifest_path}:{line_no}: record {parts[0]!r} takes {count - 1} fields, has {len(parts) - 1}."
        )

def _set_unique_field(
    state: _PartManifestState, attr: str, value: str, manifest_path: Path, line_no: int, key: str,
) -> None:
    if getattr(state, attr) is not None:
        raise ArtifactError(f"{manifest_path}:{line_no}: record {key!r} repeated.")
    setattr(state, attr, value)

def _parse_bounded_u64(
    token: str, *, base: int, lo: int, hi: int, label: str, manifest_path: Path, line_no: int,
) -> int:
    from flagmega.artifacts.serving.ggml_manifest import _parse_manifest_u64

    try:
        parsed = _parse_manifest_u64(token, base)
    except ValueError as error:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad {label} {token!r}.") from error
    if parsed < lo or parsed > hi:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad {label} {token!r}.")
    return parsed

def _record_manifest_chunk(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    from flagmega.artifacts.serving.ggml_manifest import _U64_MAX

    assert state.cuts is not None
    lo = _parse_bounded_u64(
        parts[1], base=10, lo=0, hi=_U64_MAX, label="chunk", manifest_path=manifest_path, line_no=line_no,
    )
    hi = _parse_bounded_u64(
        parts[2], base=10, lo=0, hi=_U64_MAX, label="chunk", manifest_path=manifest_path, line_no=line_no,
    )
    if not state.cuts:
        if lo != 0:
            raise ArtifactError(f"{manifest_path}:{line_no}: chunk {lo} {hi} does not continue from 0.")
        state.cuts.extend((0, hi))
    elif lo != state.cuts[-1] or hi <= lo:
        raise ArtifactError(f"{manifest_path}:{line_no}: chunk {lo} {hi} does not continue the chunks before it.")
    else:
        state.cuts.append(hi)

def _record_manifest_program(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    from flagmega.artifacts.serving.ggml_manifest import _U64_MAX

    assert state.programs is not None
    prog_id = _parse_bounded_u64(
        parts[1], base=10, lo=0, hi=_U64_MAX, label="program", manifest_path=manifest_path, line_no=line_no,
    )
    rows = _parse_bounded_u64(
        parts[2], base=10, lo=1, hi=1_000_000, label="program", manifest_path=manifest_path, line_no=line_no,
    )
    if prog_id != len(state.programs):
        raise ArtifactError(f"{manifest_path}:{line_no}: bad program record (ids count from 0 in order, rows > 0).")
    state.programs.append({"id": prog_id, "rows": rows, "artifact": parts[3], "has_flags": False, "args": []})

def _record_manifest_arg(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    from flagmega.artifacts.serving.ggml_manifest import _U64_MAX, _parse_manifest_i64

    assert state.programs is not None
    if not state.programs:
        raise ArtifactError(f"{manifest_path}:{line_no}: arg record before any program.")
    nbytes = _parse_bounded_u64(
        parts[3], base=10, lo=0, hi=_U64_MAX, label="arg", manifest_path=manifest_path, line_no=line_no,
    )
    try:
        init_off = _parse_manifest_i64(parts[4])
    except ValueError as error:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad arg record for {parts[1]!r}.") from error
    if init_off < -1:
        raise ArtifactError(f"{manifest_path}:{line_no}: bad arg record for {parts[1]!r}.")
    state.programs[-1]["args"].append((parts[1], nbytes, init_off))

def _apply_manifest_record(state: _PartManifestState, parts: list[str], manifest_path: Path, line_no: int) -> None:
    from flagmega.artifacts.serving.ggml_manifest import _I64_MAX, _U64_MAX

    assert state.weights is not None and state.derived_records is not None and state.programs is not None
    key = parts[0]
    expected_counts = {
        "target": 2, "artifact": 3, "kv_layout": 2, "block_count": 2, "capacity": 2,
        "library": 4, "rdata": 2, "chunk": 3, "weight": 5, "derived": 4, "program": 4, "flags": 2, "arg": 6,
    }
    if key not in expected_counts:
        raise ArtifactError(f"{manifest_path}:{line_no}: unknown record {key!r}.")
    _require_fields(parts, expected_counts[key], manifest_path, line_no)
    if key in ("target", "kv_layout"):
        _set_unique_field(state, key, parts[1], manifest_path, line_no, key)
    elif key == "artifact":
        _set_unique_field(state, "artifact_version", parts[1], manifest_path, line_no, key)
    elif key == "block_count":
        state.block_count = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=1_000_000, label="block_count", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "capacity":
        state.capacity = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=_I64_MAX, label="capacity", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "library":
        _set_unique_field(state, "library_name", parts[3], manifest_path, line_no, key)
        state.library_crc = _parse_bounded_u64(
            parts[1], base=16, lo=0, hi=0xFFFFFFFF, label="library", manifest_path=manifest_path, line_no=line_no,
        )
        state.library_bytes = _parse_bounded_u64(
            parts[2], base=10, lo=1, hi=_U64_MAX, label="library", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "rdata":
        if state.rdata_bytes != 0:
            raise ArtifactError(f"{manifest_path}:{line_no}: bad or repeated rdata record.")
        state.rdata_bytes = _parse_bounded_u64(
            parts[1], base=10, lo=1, hi=_U64_MAX, label="rdata", manifest_path=manifest_path, line_no=line_no,
        )
    elif key == "chunk":
        _record_manifest_chunk(state, parts, manifest_path, line_no)
    elif key == "weight":
        off = _parse_bounded_u64(
            parts[2], base=10, lo=0, hi=_U64_MAX, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        nbytes = _parse_bounded_u64(
            parts[3], base=10, lo=1, hi=_U64_MAX, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        crc_val = _parse_bounded_u64(
            parts[4], base=16, lo=0, hi=0xFFFFFFFF, label="weight", manifest_path=manifest_path, line_no=line_no,
        )
        state.weights.append((parts[1], off, nbytes, crc_val))
    elif key == "derived":
        off = _parse_bounded_u64(
            parts[1], base=10, lo=0, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        nbytes = _parse_bounded_u64(
            parts[2], base=10, lo=1, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        blob_off = _parse_bounded_u64(
            parts[3], base=10, lo=0, hi=_U64_MAX, label="derived", manifest_path=manifest_path, line_no=line_no,
        )
        state.derived_records.append((off, nbytes, blob_off))
    elif key == "program":
        _record_manifest_program(state, parts, manifest_path, line_no)
    elif key == "flags":
        if not state.programs or state.programs[-1]["has_flags"]:
            raise ArtifactError(f"{manifest_path}:{line_no}: flags record not right after its program line.")
        state.programs[-1]["has_flags"] = True
    else:
        _record_manifest_arg(state, parts, manifest_path, line_no)

def _parse_part_manifest(manifest_path: Path) -> _PartManifestState:
    from flagmega.artifacts.serving.ggml_manifest import _FMR_MANIFEST_FORMAT, _parse_manifest_u64

    try:
        raw_lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ArtifactError(f"Failed to read subpart manifest {manifest_path}: {error}") from error
    state = _PartManifestState()
    header_seen = False
    for line_no, line in enumerate(raw_lines, start=1):
        parts = line.split()
        if not parts:
            continue
        if not header_seen:
            try:
                version = _parse_manifest_u64(parts[1], 10) if len(parts) == 2 else -1
            except ValueError:
                version = -1
            if len(parts) != 2 or parts[0] != "flagmega-ggml-manifest" or version != _FMR_MANIFEST_FORMAT:
                raise ArtifactError(
                    f"{manifest_path}: not a version-{_FMR_MANIFEST_FORMAT} FlagMega ggml manifest."
                )
            header_seen = True
            continue
        if len(parts) > 7:
            raise ArtifactError(f"{manifest_path}:{line_no}: too many fields.")
        _apply_manifest_record(state, parts, manifest_path, line_no)
    if not header_seen:
        raise ArtifactError(f"{manifest_path}: subpart manifest is empty.")
    return state

def _validate_part_manifest_state(
    state: _PartManifestState, manifest_path: Path, *, derived_size: int, init_size: int,
) -> None:
    assert state.cuts is not None and state.weights is not None
    assert state.derived_records is not None and state.programs is not None
    missing = [
        label
        for label, present in (
            ("target", state.target is not None),
            ("artifact", state.artifact_version is not None),
            ("kv_layout", state.kv_layout is not None),
            ("block_count", state.block_count > 0),
            ("capacity", state.capacity > 0),
            ("library", state.library_name is not None),
            ("rdata", state.rdata_bytes > 0),
            ("chunk", len(state.cuts) >= 2),
            ("program", len(state.programs) > 0),
        )
        if not present
    ]
    if missing:
        raise ArtifactError(f"{manifest_path}: required manifest record(s) missing: {', '.join(missing)}.")
    if state.cuts[-1] != state.rdata_bytes:
        raise ArtifactError(
            f"{manifest_path}: the chunks end at {state.cuts[-1]}, but rdata is {state.rdata_bytes} bytes."
        )
    seen_weights: set[str] = set()
    for name, off, nbytes, _crc in state.weights:
        chunk_idx = 0
        while chunk_idx + 1 < len(state.cuts) and state.cuts[chunk_idx + 1] <= off:
            chunk_idx += 1
        if chunk_idx + 1 >= len(state.cuts) or off + nbytes > state.cuts[chunk_idx + 1]:
            raise ArtifactError(f"{manifest_path}: weight {name!r} [{off}, +{nbytes}) is not inside one chunk.")
        if name in seen_weights:
            raise ArtifactError(f"{manifest_path}: weight {name!r} listed twice.")
        seen_weights.add(name)
    for idx, (off, nbytes, blob_off) in enumerate(state.derived_records):
        if off + nbytes > state.rdata_bytes or blob_off + nbytes > derived_size:
            raise ArtifactError(
                f"{manifest_path}: derived constant {idx} [{off}, +{nbytes}) / blob [{blob_off}, +{nbytes}) "
                f"exceeds rdata ({state.rdata_bytes} bytes) or derived.bin ({derived_size} bytes)."
            )
    for prog in state.programs:
        if not prog["has_flags"]:
            raise ArtifactError(f"{manifest_path}: program {prog['id']} has no flags record.")
        for arg_name, nbytes, init_off in prog["args"]:
            if init_off >= 0 and init_off + nbytes > init_size:
                raise ArtifactError(
                    f"{manifest_path}: arg {arg_name!r} init range [{init_off}, +{nbytes}) "
                    f"exceeds init.bin size ({init_size} bytes)."
                )
