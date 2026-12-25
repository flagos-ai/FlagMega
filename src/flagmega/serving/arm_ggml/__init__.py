# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path

from flagmega.errors import ArtifactError

_CHUNK_SIZE = 1 << 20
_HEX = frozenset("0123456789abcdef")
_EXPECTED_META: dict[str, object] = {
    "schema": "flagmega.arm-ggml/v1",
    "hardware": "armv9-cix-p1",
    "target": "cpu-aarch64",
    "context": 2048,
    "workers": 8,
    "rows": [1, 512, 128, 32, 8],
    "quantization": "q4_0",
}
_PROGRAMS: tuple[tuple[int, int, str], ...] = (
    (0, 1, "libflagmega_generated.so"),
    (1, 512, "buckets/prefill512/libflagmega_generated.so"),
    (2, 128, "buckets/prefill128/libflagmega_generated.so"),
    (3, 32, "buckets/prefill32/libflagmega_generated.so"),
    (4, 8, "buckets/prefill8/libflagmega_generated.so"),
)
_EXPECTED_FILES = frozenset(
    {
        "artifact.json",
        "assets/rdata.bin",
        "assets/arm/ggml-cpu.manifest.in",
        "assets/arm/share.map.in",
        *(rel for _, _, rel in _PROGRAMS),
    }
)


def _exact_eq(actual: object, expected: object) -> bool:
    if isinstance(expected, int) and isinstance(actual, bool):
        return False
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(_exact_eq(a, b) for a, b in zip(actual, expected, strict=True))
        )
    return isinstance(actual, type(expected)) and actual == expected


def _resolve_inputs(root: Path, gguf: Path) -> tuple[Path, Path]:
    try:
        root_abs, gguf_abs = root.resolve(strict=True), gguf.resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"invalid root or gguf path: {exc}") from exc
    if not root_abs.is_dir() or not gguf_abs.is_file():
        raise ArtifactError("root must be a directory and gguf a regular file")
    return root_abs, gguf_abs


def _safe_path(root: Path, rel: str) -> Path:
    rel_path = Path(rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ArtifactError(f"path escapes root: {rel}")
    try:
        resolved = (root / rel_path).resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"missing artifact file: {rel}") from exc
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ArtifactError(f"invalid or escaping artifact file: {rel}")
    return resolved


def _parse_spec(spec: object, label: str) -> tuple[int, str]:
    if not isinstance(spec, dict):
        raise ArtifactError(f"invalid entry spec for {label}")
    nbytes, digest = spec.get("nbytes"), spec.get("sha256")
    if (
        isinstance(nbytes, bool)
        or not isinstance(nbytes, int)
        or nbytes < 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(ch not in _HEX for ch in digest)
    ):
        raise ArtifactError(f"invalid nbytes/sha256 for {label}")
    return nbytes, digest


def _check_file(path: Path, spec: object, label: str) -> None:
    expected_bytes, expected_sha = _parse_spec(spec, label)
    digest, total = hashlib.sha256(), 0
    try:
        with path.open("rb") as fh:
            while chunk := fh.read(_CHUNK_SIZE):
                total += len(chunk)
                digest.update(chunk)
    except OSError as exc:
        raise ArtifactError(f"failed reading {label}: {exc}") from exc
    if total != expected_bytes or digest.hexdigest() != expected_sha:
        raise ArtifactError(f"integrity mismatch for {label}")


def _check_manifest(manifest: object) -> dict:
    if not isinstance(manifest, dict):
        raise ArtifactError("manifest must be a JSON object")
    for key, expected in _EXPECTED_META.items():
        if not _exact_eq(manifest.get(key), expected):
            raise ArtifactError(f"manifest field {key!r} mismatch")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != _EXPECTED_FILES:
        raise ArtifactError("manifest files must match the exact 9 required entries")
    return manifest


def verify_arm_ggml(root: Path, gguf: Path, pin: str) -> dict:
    if not isinstance(pin, str) or len(pin) != 64 or any(c not in _HEX for c in pin):
        raise ArtifactError("invalid manifest sha256 pin")
    root_abs, gguf_abs = _resolve_inputs(root, gguf)
    manifest_path = _safe_path(root_abs, "arm-ggml.json")
    digest, chunks = hashlib.sha256(), []
    try:
        with manifest_path.open("rb") as fh:
            while chunk := fh.read(_CHUNK_SIZE):
                digest.update(chunk)
                chunks.append(chunk)
    except OSError as exc:
        raise ArtifactError(f"failed reading arm-ggml.json: {exc}") from exc
    if digest.hexdigest() != pin:
        raise ArtifactError("arm-ggml.json sha256 does not match pin")
    try:
        manifest = _check_manifest(json.loads(b"".join(chunks).decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"invalid arm-ggml.json: {exc}") from exc
    for rel in sorted(_EXPECTED_FILES):
        _check_file(_safe_path(root_abs, rel), manifest["files"][rel], rel)
    _check_file(gguf_abs, manifest.get("gguf"), "gguf")
    return manifest


def _write_private(path: Path, text: str) -> None:
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
    except OSError as exc:
        raise ArtifactError(f"failed writing {path}: {exc}") from exc


def _validate_state_directory(state: Path) -> None:
    if state.is_symlink():
        raise ArtifactError("state directory must not be a symlink")
    if state.exists():
        if not state.is_dir():
            raise ArtifactError("state path must be a directory")
        st = state.stat()
        if st.st_uid != os.getuid() or stat.S_IMODE(st.st_mode) & 0o077:
            raise ArtifactError("state directory must be private (0700)")
        if any(state.iterdir()):
            raise ArtifactError("state directory must be empty")


def render_arm_ggml(root: Path, gguf: Path, state: Path, manifest: dict) -> None:
    _check_manifest(manifest)
    root_abs, gguf_abs = _resolve_inputs(root, gguf)
    _validate_state_directory(state)
    state_abs = state.resolve()
    paths = (root_abs, gguf_abs, state_abs)
    if any(ch.isspace() for p in paths for ch in str(p)):
        raise ArtifactError("root, gguf, and state paths must not contain whitespace")
    replacements = {
        "@ROOT@": str(root_abs),
        "@GGUF@": str(gguf_abs),
        "@STATE@": str(state_abs),
    }
    rendered: dict[str, str] = {}
    for name, rel in (
        ("share.map", "assets/arm/share.map.in"),
        ("ggml-cpu.manifest", "assets/arm/ggml-cpu.manifest.in"),
    ):
        try:
            text = _safe_path(root_abs, rel).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ArtifactError(f"failed reading {rel}: {exc}") from exc
        for token, value in replacements.items():
            text = text.replace(token, value)
        if any(token in text for token in replacements):
            raise ArtifactError(f"unresolved placeholder in {rel}")
        rendered[name] = text
    files = manifest["files"]
    rdata_bytes, _ = _parse_spec(files["assets/rdata.bin"], "assets/rdata.bin")
    gguf_bytes, _ = _parse_spec(manifest.get("gguf"), "gguf")
    expected_head = [
        "FMSHARE 1",
        f"rdata {root_abs / 'assets/rdata.bin'} {rdata_bytes}",
        f"gguf {gguf_abs} {gguf_bytes}",
    ]
    if rendered["share.map"].splitlines()[:3] != expected_head:
        raise ArtifactError("rendered share.map header mismatch")
    expected_progs = [
        [
            "program",
            str(idx),
            str(rows),
            "1",
            str(root_abs / rel),
            _parse_spec(files[rel], rel)[1],
        ]
        for idx, rows, rel in _PROGRAMS
    ]
    progs, share_maps = [], []
    for line in rendered["ggml-cpu.manifest"].splitlines():
        parts = line.split()
        if parts and parts[0] == "program":
            progs.append(parts)
        elif parts and parts[0] == "share_map":
            share_maps.append(parts)
    if progs != expected_progs:
        raise ArtifactError("rendered ggml-cpu.manifest program lines mismatch")
    if share_maps != [["share_map", str(state_abs / "share.map")]]:
        raise ArtifactError("rendered ggml-cpu.manifest share_map line mismatch")
    if not state.exists():
        try:
            state.mkdir(parents=True, mode=0o700)
            os.chmod(state, 0o700)
        except OSError as exc:
            raise ArtifactError(f"failed creating state directory: {exc}") from exc
    _write_private(state_abs / "share.map", rendered["share.map"])
    _write_private(state_abs / "ggml-cpu.manifest", rendered["ggml-cpu.manifest"])
