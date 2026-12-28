# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate saved data against its publication or artifact contract."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path


def _read_existing_publication(manifest_file):
    from flagmega.optimize.publishing.artifacts.schema import PUBLISHED_SCHEMA

    if manifest_file.is_file():
        try:
            prev = json.loads(manifest_file.read_text(encoding="utf-8"))
            if (
                isinstance(prev, Mapping)
                and prev.get("schema") == PUBLISHED_SCHEMA
                and isinstance(prev.get("entries"), Mapping)
            ):
                return dict(prev["entries"])
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


def verify_published(
    bundle_root: str | Path,
    *,
    expected_best_sha256: str | None = None,
    allow_superseded: bool = False,
) -> list[str]:
    """Verify an export, optionally accepting a historical digest with matching kernel source."""

    from flagmega.optimize.publishing.artifacts.schema import PUBLISHED_FILENAME, PUBLISHED_SCHEMA

    root = Path(bundle_root).expanduser().resolve()
    if not root.is_dir():
        return [f"{root}: published artifacts directory is missing"]

    problems: list[str] = []
    manifest_file = root / PUBLISHED_FILENAME
    if not manifest_file.is_file():
        problems.append(
            f"{manifest_file}: missing published artifacts manifest; run `flagmega opt artifact publish`"
        )
        return problems

    try:
        document = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return [f"{manifest_file}: invalid JSON ({error})"]

    if not isinstance(document, Mapping) or document.get("schema") != PUBLISHED_SCHEMA:
        return [f"{manifest_file}: expected schema {PUBLISHED_SCHEMA!r}"]

    entries = document.get("entries")
    if not isinstance(entries, Mapping) or not entries:
        return [f"{manifest_file}: records no published artifact entries"]

    tracked_files: set[str] = {PUBLISHED_FILENAME}
    digests: set[str] = set()
    _verify_published_entries(entries, problems, digests, allow_superseded, tracked_files, root)

    _verify_publication_paths(root, problems, tracked_files)

    if expected_best_sha256 and expected_best_sha256 not in digests:
        problems.append(
            f"{PUBLISHED_FILENAME} pins {[d[:12] for d in sorted(digests)]}, "
            f"missing final best artifact {expected_best_sha256[:12]}; run `flagmega opt artifact publish`"
        )
    return problems


def _verify_published_entries(entries, problems, digests, allow_superseded, tracked_files, root):
    from flagmega.optimize.publishing.artifacts.schema import (
        _PUBLISHED_KERNELS,
        _SHA256,
        PUBLISHED_FILENAME,
        _sha256_file,
    )

    for key, entry in sorted(entries.items()):
        if not isinstance(entry, Mapping):
            problems.append(f"entry {key!r} is not an object")
            continue
        sha = entry.get("artifact_sha256")
        if isinstance(sha, str) and sha:
            digests.add(sha)
        files = entry.get("files")
        if not isinstance(files, Mapping) or not files:
            problems.append(f"entry {key!r} lists no exported files")
            continue
        if "supersedes_artifact_sha256" in entry:
            supersedes = entry["supersedes_artifact_sha256"]
            if not isinstance(supersedes, str) or not _SHA256.fullmatch(supersedes):
                problems.append(f"entry {key!r} has an invalid supersedes_artifact_sha256")
            elif allow_superseded:
                kernels_sha256 = entry.get("supersedes_kernels_sha256")
                kernels_rel = [(Path(key) / path).as_posix() for path in _PUBLISHED_KERNELS.values()]
                if (
                    isinstance(kernels_sha256, str)
                    and _SHA256.fullmatch(kernels_sha256)
                    and sum(files.get(path) == kernels_sha256 for path in kernels_rel) == 1
                ):
                    digests.add(supersedes)
                else:
                    problems.append(f"entry {key!r} has no matching supersedes_kernels_sha256 for its kernel source")
        for rel, expected_sha in sorted(files.items()):
            tracked_files.add(str(rel))
            target = root / str(rel)
            if not target.is_file():
                problems.append(f"{rel}: listed in {PUBLISHED_FILENAME} but missing on disk")
            elif _sha256_file(target) != expected_sha:
                problems.append(
                    f"{rel}: on-disk bytes differ from {PUBLISHED_FILENAME}; re-run `flagmega opt artifact publish`"
                )


def _verify_publication_paths(root, problems, tracked_files):
    from flagmega.optimize.publishing.artifacts.schema import FORBIDDEN_NAMES, FORBIDDEN_SUFFIXES, PUBLISHED_FILENAME

    for path in sorted(root.rglob("*")):
        if path.is_dir():
            if path.name == "__pycache__":
                problems.append(f"{path.relative_to(root).as_posix()}: __pycache__ clutter in published artifacts")
            continue
        rel = path.relative_to(root).as_posix()
        if (path.name in FORBIDDEN_NAMES or path.suffix.lower() in FORBIDDEN_SUFFIXES
                or (path.is_file() and _has_flat_binary_magic(path))):
            problems.append(f"{rel}: forbidden binary or clutter file in published artifacts")
        elif rel not in tracked_files:
            problems.append(f"{rel}: untracked stale file not in {PUBLISHED_FILENAME}")


def _has_flat_binary_magic(path):
    with path.open("rb") as handle:
        return handle.read(4) == b"bFLT"
