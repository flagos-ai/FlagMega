# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Published-artifact schema constants and atomic hashing helpers."""

from __future__ import annotations

import hashlib
import os
import re
from itertools import pairwise
from pathlib import Path

PUBLISHED_SCHEMA = "flagmega.optimize.published-artifacts/v1"
PUBLISHED_FILENAME = "published.json"
_PUBLISHED_KERNELS = {
    backend: Path("generated") / f"generated_kernels.{suffix}"
    for backend, suffix in (("triton", "py"), ("cpp", "cpp"))
}
FORBIDDEN_SUFFIXES = frozenset({
    ".bin", ".gguf", ".pt", ".pth", ".safetensors", ".pyc", ".pyo", ".so", ".cubin", ".o", ".a", ".bflt",
})
FORBIDDEN_NAMES = frozenset({".gitkeep", ".DS_Store"})
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _protected_output(target: Path) -> bool:
    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(pairwise(parts))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if (
            candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256")
            and candidate.parent.name == "optimize"
        ):
            return True
    return False


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        temp.write_bytes(payload)
        os.replace(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
