# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "src" / "flagmega"

_IGNORED_PARTS = frozenset({".git", ".local", "__pycache__", ".pytest_cache", ".mypy_cache", "build"})


def _live_files_under(path: Path):
    for directory, dirs, files in os.walk(path):
        dirs[:] = sorted(set(dirs) - _IGNORED_PARTS)
        for name in sorted(files):
            file = Path(directory) / name
            if _has_live_files(file):
                yield file


def _has_live_files(path: Path) -> bool:
    if _IGNORED_PARTS.intersection(path.relative_to(REPO).parts if path.is_relative_to(REPO) else path.parts):
        return False
    if path.is_file():
        return path.suffix.lower() not in {".pyc", ".pyo"}
    return path.is_dir() and next(_live_files_under(path), None) is not None


