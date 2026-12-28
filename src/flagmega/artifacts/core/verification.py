# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Host-local proof reuse for unchanged, already verified immutable source snapshots."""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # Windows has no POSIX fcntl; fall back to unlocked host receipts.
    fcntl = None
import hashlib
import json
import os
import socket
import sys
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flagmega.errors import ArtifactError
from flagmega.io.file_integrity import FileIdentity, file_identity, write_text_atomic

_SCHEMA = "flagmega.verified-source-file/v2"
_INODE_CLOCK = 5 if sys.platform.startswith("linux") else getattr(time, "CLOCK_REALTIME", None)


@contextmanager
def _locked_receipt(identity: FileIdentity, digest: str):
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    root = cache_home / "flagtree" / "flagmega-source-verification" / socket.gethostname()
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps([_SCHEMA, identity, digest], separators=(",", ":")).encode()).hexdigest()
    receipt = root / f"{key}.json"
    with (root / f"{key}.lock").open("ab") as lock:
        if fcntl is not None:
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield receipt
        finally:
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_UN)


def _proof(identity: FileIdentity, digest: str) -> dict[str, Any]:
    return {"schema": _SCHEMA, "identity": list(identity), "sha256": digest}


def _write_receipt(path: Path, proof: dict[str, Any]) -> None:
    write_text_atomic(path, json.dumps(proof, separators=(",", ":")))


def _require_unchanged(path: Path, identity: FileIdentity) -> None:
    if file_identity(path) != identity:
        raise ArtifactError(f"Rdata source changed while verifying its hash: {path}.")


def _wait_past_ctime(ctime_ns: int) -> bool:
    clock_gettime_ns = getattr(time, "clock_gettime_ns", None)
    while (
        clock_gettime_ns(_INODE_CLOCK)
        if clock_gettime_ns is not None and _INODE_CLOCK is not None
        else time.time_ns()
    ) <= ctime_ns:
        if ctime_ns > time.time_ns():
            return False
        time.sleep(0.001)
    return True


def remember_snapshot_digest(path: Path, digest: str, identity: FileIdentity) -> None:
    """Register the publisher's copy proof, bound to its observed file version."""
    with _locked_receipt(identity, digest) as receipt:
        reusable = _wait_past_ctime(identity[-1])
        _require_unchanged(path, identity)
        if reusable:
            _write_receipt(receipt, _proof(identity, digest))


def verified_source_digest(path: Path, expected: str, hash_file: Callable[[Path], str]) -> str:
    """Audit an unknown version once, sharing the proof with concurrent ranks."""
    identity = file_identity(path)
    proof = _proof(identity, expected)
    with _locked_receipt(identity, expected) as receipt:
        reusable = _wait_past_ctime(identity[-1])
        _require_unchanged(path, identity)
        if reusable:
            try:
                cached = json.loads(receipt.read_text())
            except (FileNotFoundError, json.JSONDecodeError, UnicodeError):
                cached = None
            if cached == proof:
                return expected
        actual = hash_file(path)
        _require_unchanged(path, identity)
        if reusable and actual == expected:
            _write_receipt(receipt, proof)
        return actual


__all__ = [
    "FileIdentity",
    "file_identity",
    "remember_snapshot_digest",
    "verified_source_digest",
]
