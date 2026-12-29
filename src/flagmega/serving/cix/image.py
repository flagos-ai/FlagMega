# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import stat
from pathlib import Path

from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import hash_file

TRUSTED_PIN = "bab80650a14e8108376f0ba97d26571a139a49e6318d89b2654afa1c63af7003"
_MANIFEST_NAME = "cix-p1.json"
_ARTIFACT_SHA256 = "53155c3b17acfb908944ce307b87e74053fa48061371fc18b1ba00f973c4c826"
_EXPECTED_FIELDS: dict[str, object] = {
    "schema": "flagmega.cix-p1/v1",
    "hardware": "armv9-cix-p1",
    "target": "cpu-aarch64",
    "backend": "cpp",
    "quantization": "q4_0",
    "workers": 8,
    "context": 2048,
}
_REQUIRED_FILES = frozenset(
    {
        "artifact.json",
        "assets/rdata.bin",
        "assets/host_tables/0000.bin",
        "assets/host_tables/ple.json",
        "libflagmega_generated.so",
        *(f"buckets/prefill{b}/libflagmega_generated.so" for b in (8, 32, 128, 512)),
    }
)


def has_cix_image(root: Path) -> bool:
    if os.path.lexists(root / _MANIFEST_NAME):
        return True
    # Legacy ARM packages use the same decode descriptor. A missing native
    # manifest must never silently downgrade this image to a single program.
    if os.path.lexists(root / "arm-ggml.json"):
        return False
    descriptor = root / "artifact.json"
    try:
        return descriptor.is_file() and descriptor.stat().st_size == 15418 and hash_file(descriptor) == _ARTIFACT_SHA256
    except OSError:
        return False


def _safe_file(root_real: Path, rel: str) -> tuple[Path, int]:
    rel_path = Path(rel)
    if rel_path.is_absolute() or not rel_path.parts or any(p in ("", ".", "..") for p in rel_path.parts):
        raise ArtifactError(f"Invalid CIX P1 path: {rel}")
    cur = root_real
    for i, part in enumerate(rel_path.parts):
        cur = cur / part
        try:
            st = cur.lstat()
        except OSError as exc:
            raise ArtifactError(f"Missing CIX P1 path: {rel}") from exc
        if not (stat.S_ISREG(st.st_mode) if i == len(rel_path.parts) - 1 else stat.S_ISDIR(st.st_mode)):
            raise ArtifactError(f"Symlink or invalid entry in CIX P1 image: {rel}")
    if not (resolved := cur.resolve(strict=True)).is_relative_to(root_real):
        raise ArtifactError(f"Path escapes CIX P1 root: {rel}")
    return resolved, st.st_size


def verify_cix_image(root: Path) -> str:
    try:
        if not stat.S_ISDIR(root.lstat().st_mode):
            raise ArtifactError(f"CIX P1 root must be a real directory: {root}")
        root_real = root.resolve(strict=True)
    except OSError as exc:
        raise ArtifactError(f"CIX P1 root not accessible: {root}") from exc
    manifest_path, _ = _safe_file(root_real, _MANIFEST_NAME)
    if (pin := hash_file(manifest_path)) != TRUSTED_PIN:
        raise ArtifactError(f"Untrusted CIX P1 manifest sha256: {pin}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ArtifactError("Invalid CIX P1 manifest JSON") from exc
    if not isinstance(manifest, dict) or any(
        isinstance(manifest.get(k), (bool, float)) or manifest.get(k) != v for k, v in _EXPECTED_FIELDS.items()
    ):
        raise ArtifactError("CIX P1 manifest metadata mismatch")
    if not isinstance(files := manifest.get("files"), dict) or set(files) != _REQUIRED_FILES:
        raise ArtifactError("CIX P1 manifest files mismatch")
    for rel in sorted(_REQUIRED_FILES):
        spec = files[rel]
        nbytes, sha256 = (spec.get("nbytes"), spec.get("sha256")) if isinstance(spec, dict) else (None, None)
        if not isinstance(nbytes, int) or isinstance(nbytes, bool) or nbytes < 0 or not isinstance(sha256, str):
            raise ArtifactError(f"Invalid CIX P1 file spec: {rel}")
        path, size = _safe_file(root_real, rel)
        if size != nbytes or len(sha256) != 64 or hash_file(path) != sha256:
            raise ArtifactError(f"CIX P1 file integrity mismatch: {rel}")
    return pin
