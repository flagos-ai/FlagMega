# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify GGML provider manifests and runtime asset integrity."""

from __future__ import annotations

import hashlib
import json
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from flagmega.artifacts.serving.ggml_part_manifest import _PartManifestState

from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.artifacts.serve_package import verify_serve_file_entries
from flagmega.errors import ArtifactError

HEXAGON_GGML_SERVE_SCHEMA = "flagmega.hexagon-ggml-serve/v1"

HEXAGON_GGML_BACKEND = "hexagon-ggml"

_IGNORED_EXPORT_FILES = frozenset({"artifact.json", "SHA256SUMS.txt", ".gitattributes", ".gitignore"})

def is_hexagon_ggml_manifest(manifest: Mapping[str, Any] | None) -> bool:
    """Return True when ``manifest`` describes a Hexagon ggml-flagos serve-only artifact."""
    if not isinstance(manifest, Mapping):
        return False
    return (
        manifest.get("schema") == HEXAGON_GGML_SERVE_SCHEMA
        or str(manifest.get("codegen_backend") or "") == HEXAGON_GGML_BACKEND
    )

def _canonical_files_digest(files: Mapping[str, Mapping[str, Any]]) -> str:
    payload = json.dumps(
        {key: {"nbytes": int(val["nbytes"]), "sha256": str(val["sha256"])} for key, val in sorted(files.items())},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

def _read_part_manifest_capacity(manifest_path: Path) -> int:
    if not manifest_path.is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing subpart manifest {manifest_path}.")
    try:
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ArtifactError(f"Failed to read subpart manifest {manifest_path}: {error}") from error
    for line in lines:
        parts = line.split()
        if len(parts) == 2 and parts[0] == "capacity":
            try:
                capacity = int(parts[1])
            except ValueError as error:
                raise ArtifactError(f"Invalid capacity line {line!r} in {manifest_path}.") from error
            if capacity <= 0:
                raise ArtifactError(f"Subpart manifest {manifest_path} capacity must be positive, got {capacity}.")
            return capacity
    raise ArtifactError(f"Subpart manifest {manifest_path} is missing a 'capacity <tokens>' entry.")

def _resolve_parts_context(parts_dir: Path, subparts: int) -> int:
    if subparts <= 0:
        raise ArtifactError(f"Hexagon serve artifact subparts must be positive, got {subparts}.")
    capacities: list[tuple[int, int]] = []
    for idx in range(subparts):
        manifest_file = parts_dir / f"decode-s{idx}" / "assets" / "ggml" / "manifest.txt"
        capacities.append((idx, _read_part_manifest_capacity(manifest_file)))
    expected = capacities[0][1]
    for idx, cap in capacities[1:]:
        if cap != expected:
            raise ArtifactError(
                f"Subpart context capacity mismatch: decode-s0 has {expected}, decode-s{idx} has {cap}."
            )
    return expected

_REQUIRED_BIN_FILES = ("ggml-flagos.dll", "flagmega_rt.dll", "flagmega_hexagon_host.dll")

_REQUIRED_NPU_FILES = ("libhexagon_buffer_runner_skel.so",)

_REQUIRED_PART_GGML_FILES = ("manifest.txt", "derived.bin", "init.bin")

def _join_rel(parent: str, name: str) -> str:
    return name if not parent or parent == "." else f"{parent}/{name}"

def _require_runtime_file(root: Path, files: Mapping[str, Any], rel_path: str, label: str) -> None:
    if rel_path not in files:
        raise ArtifactError(
            f"Hexagon serve artifact manifest 'files' is missing required {label} {rel_path!r}."
        )
    if not resolve_artifact_path(root, rel_path).is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing required {label} {rel_path!r}.")

_FMR_MANIFEST_FORMAT = 2

_FMR_CHUNK_TABLE_MAGIC = 0x314B4E5548434D46

_FMR_CHUNK_TABLE_MAX = 4096

_U64_MAX = (1 << 64) - 1

_I64_MAX = (1 << 63) - 1

_I64_MIN = -(1 << 63)

def _parse_manifest_u64(token: str, base: int) -> int:
    if not token or token[0] in "+-":
        raise ValueError(f"invalid unsigned integer {token!r}")
    if base == 10:
        if not token.isascii() or not token.isdigit():
            raise ValueError(f"invalid unsigned decimal {token!r}")
        value = int(token, 10)
    elif base == 16:
        digits = token[2:] if token.lower().startswith("0x") else token
        if not digits or not all(ch in "0123456789abcdefABCDEF" for ch in digits):
            raise ValueError(f"invalid unsigned hex {token!r}")
        value = int(digits, 16)
    else:
        raise ValueError(f"unsupported base {base}")
    if value < 0 or value > _U64_MAX:
        raise ValueError(f"unsigned integer out of range: {token!r}")
    return value

def _parse_manifest_i64(token: str) -> int:
    if not token:
        raise ValueError("empty signed integer")
    digits = token[1:] if token[0] in "+-" else token
    if not digits or not digits.isascii() or not digits.isdigit():
        raise ValueError(f"invalid signed integer {token!r}")
    value = int(token, 10)
    if value < _I64_MIN or value > _I64_MAX:
        raise ValueError(f"signed integer out of range: {token!r}")
    return value

def _verify_part_manifest_assets(
    manifest_path: Path,
    library_path: Path,
    derived_path: Path,
    init_path: Path,
    *,
    verify_payloads: bool,
) -> _PartManifestState:
    """Validate ``assets/ggml/manifest.txt`` against the native ``fmr_manifest_open`` contract."""
    from flagmega.artifacts.serving.ggml_part_manifest import (
        _check_library_chunk_tables,
        _parse_part_manifest,
        _validate_part_manifest_state,
    )

    state = _parse_part_manifest(manifest_path)
    _validate_part_manifest_state(
        state, manifest_path, derived_size=derived_path.stat().st_size, init_size=init_path.stat().st_size,
    )
    assert state.library_name is not None and state.cuts is not None
    if state.library_name != library_path.name:
        raise ArtifactError(
            f"Subpart manifest {manifest_path} expects library {state.library_name!r}, "
            f"but runtime.library is {library_path.name!r}."
        )
    actual_bytes = library_path.stat().st_size
    if actual_bytes != state.library_bytes:
        raise ArtifactError(
            f"Subpart manifest {manifest_path} expects library size {state.library_bytes} bytes, "
            f"got {actual_bytes} bytes for {library_path.name!r}."
        )
    if verify_payloads:
        lib_data = library_path.read_bytes()
        actual_crc = zlib.crc32(lib_data) & 0xFFFFFFFF
        if actual_crc != state.library_crc:
            raise ArtifactError(
                f"Subpart manifest {manifest_path} expects library CRC-32 {state.library_crc:08x}, "
                f"got {actual_crc:08x} for {library_path.name!r}."
            )
        _check_library_chunk_tables(lib_data, state.cuts, library_path, manifest_path)
    return state

def _verify_bundle_part_compatibility(
    part_states: Sequence[_PartManifestState],
    *,
    expected_target: str | None,
    runtime_context: int,
) -> None:
    """Enforce whole-bundle provider invariants matching ``ggml-flagos`` ``load_manifest_sub``."""

    first = part_states[0]
    for idx, state in enumerate(part_states):
        if state.kv_layout != "llama":
            raise ArtifactError(
                f"Subpart decode-s{idx} uses unsupported kv_layout {state.kv_layout!r}; "
                "ggml-flagos Hexagon provider requires 'llama'."
            )
        if expected_target and state.target != expected_target:
            raise ArtifactError(
                f"Subpart decode-s{idx} target {state.target!r} disagrees with bundle target {expected_target!r}."
            )
        if state.target != first.target:
            raise ArtifactError(
                f"Subpart target mismatch: decode-s0 has {first.target!r}, decode-s{idx} has {state.target!r}."
            )
        if state.block_count != first.block_count:
            raise ArtifactError(
                f"Subpart block_count mismatch: decode-s0 has {first.block_count}, "
                f"decode-s{idx} has {state.block_count}."
            )
        if state.capacity != first.capacity:
            raise ArtifactError(
                f"Subpart context capacity mismatch: decode-s0 has {first.capacity}, "
                f"decode-s{idx} has {state.capacity}."
            )
    if runtime_context != first.capacity:
        raise ArtifactError(
            f"Hexagon serve artifact runtime.context ({runtime_context}) disagrees with compiled part manifest "
            f"capacity ({first.capacity})."
        )

def _verify_runtime_entries(
    root: Path,
    runtime: Mapping[str, Any],
    files: Mapping[str, Any],
    *,
    expected_target: str | None = None,
    verify_payloads: bool = False,
) -> None:
    from flagmega.artifacts.serving.ggml_pack import _parse_positive_int

    server_rel = str(runtime["server_binary"])
    library_rel = str(runtime["library"])
    _require_runtime_file(root, files, server_rel, "runtime file")
    _require_runtime_file(root, files, library_rel, "runtime file")

    bin_dir_rel = Path(server_rel).parent.as_posix()
    for name in _REQUIRED_BIN_FILES:
        _require_runtime_file(root, files, _join_rel(bin_dir_rel, name), "launcher/provider library")

    npu_dir_rel = Path(library_rel).parent.as_posix()
    for name in _REQUIRED_NPU_FILES:
        _require_runtime_file(root, files, _join_rel(npu_dir_rel, name), "Hexagon DSP skeleton")

    catalog_rel = str(runtime.get("catalog") or "").strip()
    if not catalog_rel:
        raise ArtifactError("Hexagon serve artifact runtime section is missing 'catalog'.")
    _require_runtime_file(root, files, catalog_rel, "Windows catalog file")

    for optional_key, label in (("certificate", "certificate file"), ("enable_script", "enable script")):
        rel_value = runtime.get(optional_key)
        if rel_value:
            _require_runtime_file(root, files, str(rel_value), label)

    subparts = _parse_positive_int(runtime["subparts"], "runtime.subparts")
    parts_rel = str(runtime["parts_dir"]).strip("/")
    parts_dir = resolve_artifact_path(root, parts_rel)
    library_path = resolve_artifact_path(root, library_rel)
    part_states: list[_PartManifestState] = []
    for idx in range(subparts):
        part_ggml_rel = f"{parts_rel}/decode-s{idx}/assets/ggml"
        for filename in _REQUIRED_PART_GGML_FILES:
            _require_runtime_file(root, files, f"{part_ggml_rel}/{filename}", "subpart asset")
        part_ggml_dir = parts_dir / f"decode-s{idx}" / "assets" / "ggml"
        part_states.append(
            _verify_part_manifest_assets(
                part_ggml_dir / "manifest.txt",
                library_path,
                part_ggml_dir / "derived.bin",
                part_ggml_dir / "init.bin",
                verify_payloads=verify_payloads,
            )
        )

    runtime_context = _parse_positive_int(runtime["context"], "runtime.context")
    _verify_bundle_part_compatibility(
        part_states,
        expected_target=expected_target,
        runtime_context=runtime_context,
    )
    gguf_meta = runtime.get("gguf")
    if isinstance(gguf_meta, Mapping) and gguf_meta.get("path"):
        rel_gguf = str(gguf_meta["path"])
        if rel_gguf not in files:
            raise ArtifactError(f"Hexagon serve artifact manifest 'files' is missing bundled GGUF {rel_gguf!r}.")
        expected = str(gguf_meta.get("sha256") or "").strip().lower()
        recorded = str(files[rel_gguf]["sha256"]).strip().lower()
        if expected and expected != recorded:
            raise ArtifactError(f"Hexagon serve artifact runtime.gguf.sha256 disagrees with files[{rel_gguf!r}].")

def verify_hexagon_ggml_artifact(
    artifact_dir: str | Path,
    *,
    verify_payloads: bool = True,
    trust_verified: bool = False,
) -> dict[str, Any]:
    """Verify a ``flagmega.hexagon-ggml-serve/v1`` directory and its file digests."""
    root = Path(artifact_dir).expanduser().resolve()
    manifest_path = root / "artifact.json"
    if not manifest_path.is_file():
        raise ArtifactError(f"Hexagon serve artifact is missing artifact.json under {root}.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Invalid JSON in {manifest_path}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != HEXAGON_GGML_SERVE_SCHEMA:
        raise ArtifactError(f"Expected {HEXAGON_GGML_SERVE_SCHEMA} in {manifest_path}.")
    if manifest.get("status") != "executable":
        raise ArtifactError(f"Hexagon serve artifact status must be 'executable', got {manifest.get('status')!r}.")
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ArtifactError("Hexagon serve artifact manifest is missing the 'runtime' section.")
    for required_key in ("server_binary", "library", "parts_dir", "subparts", "context"):
        if required_key not in runtime:
            raise ArtifactError(f"Hexagon serve artifact runtime section is missing {required_key!r}.")

    files = manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise ArtifactError("Hexagon serve artifact manifest must declare a non-empty 'files' map.")
    verify_serve_file_entries(root, files, verify_payloads=verify_payloads, trust_verified=trust_verified)
    recorded_hash = manifest.get("artifact_semantic_hash")
    expected_hash = _canonical_files_digest(files)
    if recorded_hash != expected_hash:
        raise ArtifactError(
            f"Hexagon serve artifact semantic hash mismatch: expected {expected_hash}, got {recorded_hash!r}."
        )
    expected_target = str(manifest.get("target") or "").strip() or None
    _verify_runtime_entries(
        root,
        runtime,
        files,
        expected_target=expected_target,
        verify_payloads=verify_payloads and not trust_verified,
    )
    return manifest
