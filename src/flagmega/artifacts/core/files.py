# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared file staging and manifest file-entry verification primitives."""

from __future__ import annotations

import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.io.artifact_paths import resolve_artifact_path
from flagmega.io.file_integrity import hash_file


def link_or_copy(src: Path, dst: Path, *, hardlink: bool = True) -> None:
    """Materialize ``src`` at ``dst``, preferring a hard link when enabled."""

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def paths_overlap(first: Path, second: Path) -> bool:
    """Return True when two resolved paths are equal or nested inside one another."""

    return first == second or first.is_relative_to(second) or second.is_relative_to(first)


def verify_file_entries(
    root: Path,
    files: Mapping[str, Any],
    *,
    verify_payloads: bool,
    trust_verified: bool,
    always_hash: frozenset[str] = frozenset(),
    required_files: Sequence[str] = (),
    always_hash_suffixes: tuple[str, ...] = (".so",),
) -> None:
    """Verify every ``{nbytes, sha256}`` record in a manifest files table against disk."""

    for required in required_files:
        if required not in files:
            raise ArtifactError(f"Serve artifact is missing required file {required!r}.")
    for rel_path, desc in files.items():
        if not isinstance(rel_path, str) or not rel_path:
            raise ArtifactError(f"Invalid relative file path {rel_path!r} in serve artifact manifest.")
        if not isinstance(desc, Mapping) or "nbytes" not in desc or "sha256" not in desc:
            raise ArtifactError(f"Malformed file entry {rel_path!r} in serve artifact manifest.")
        target = resolve_artifact_path(root, rel_path)
        if not target.is_file():
            raise ArtifactError(f"Missing serve artifact file {rel_path!r}.")
        expected_nbytes = int(desc["nbytes"])
        actual_nbytes = target.stat().st_size
        if actual_nbytes != expected_nbytes:
            raise ArtifactError(
                f"Size mismatch for serve artifact file {rel_path!r}: "
                f"expected {expected_nbytes} bytes, got {actual_nbytes}."
            )
        must_hash = (
            verify_payloads
            or rel_path in always_hash
            or any(rel_path.endswith(suffix) for suffix in always_hash_suffixes)
        )
        if must_hash and not trust_verified:
            expected_sha = str(desc["sha256"]).strip().lower()
            actual_sha = hash_file(target).lower()
            if actual_sha != expected_sha:
                raise ArtifactError(
                    f"SHA-256 digest mismatch for serve artifact file {rel_path!r}: "
                    f"expected {expected_sha}, got {actual_sha}."
                )


__all__ = [
    "link_or_copy",
    "paths_overlap",
    "verify_file_entries",
]
