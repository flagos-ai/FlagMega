# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical JSON serialization and strict parsing helpers for artifact manifests."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(value: Any) -> bytes:
    """Serialize ``value`` deterministically as canonical UTF-8 JSON bytes."""

    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def json_sha256(value: Any) -> str:
    """Return the SHA-256 hex digest of ``canonical_json(value)``."""

    return hashlib.sha256(canonical_json(value)).hexdigest()


def strict_json_loads(raw: str | bytes | bytearray) -> Any:
    """Parse JSON while rejecting duplicate object keys and NaN/Infinity constants."""

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}.")
            result[key] = value
        return result

    def reject_constant(value: str) -> Any:
        raise ValueError(f"Invalid JSON constant {value!r}.")

    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


__all__ = [
    "canonical_json",
    "json_sha256",
    "strict_json_loads",
]
