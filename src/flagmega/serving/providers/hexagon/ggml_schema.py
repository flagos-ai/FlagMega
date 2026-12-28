# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared constants and scalar parsers for Hexagon GGML provider bundles."""

from __future__ import annotations

from typing import Any

from flagmega.errors import ArtifactError

HEXAGON_GGML_SERVE_SCHEMA = "flagmega.hexagon-ggml-serve/v1"
HEXAGON_GGML_BACKEND = "hexagon-ggml"

IGNORED_EXPORT_FILES = frozenset({"artifact.json", "SHA256SUMS.txt", ".gitattributes", ".gitignore"})

FMR_MANIFEST_FORMAT = 2
FMR_CHUNK_TABLE_MAGIC = 0x314B4E5548434D46
FMR_CHUNK_TABLE_MAX = 4096
U64_MAX = (1 << 64) - 1
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)


def parse_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool):
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {value!r}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise ArtifactError(
            f"Hexagon serve artifact {label} must be a positive integer, got {value!r}."
        ) from error
    if parsed <= 0:
        raise ArtifactError(f"Hexagon serve artifact {label} must be a positive integer, got {parsed}.")
    return parsed


def parse_manifest_u64(token: str, base: int) -> int:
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
    if value < 0 or value > U64_MAX:
        raise ValueError(f"unsigned integer out of range: {token!r}")
    return value


def parse_manifest_i64(token: str) -> int:
    if not token:
        raise ValueError("empty signed integer")
    digits = token[1:] if token[0] in "+-" else token
    if not digits or not digits.isascii() or not digits.isdigit():
        raise ValueError(f"invalid signed integer {token!r}")
    value = int(token, 10)
    if value < I64_MIN or value > I64_MAX:
        raise ValueError(f"signed integer out of range: {token!r}")
    return value


__all__ = [
    "FMR_CHUNK_TABLE_MAGIC",
    "FMR_CHUNK_TABLE_MAX",
    "FMR_MANIFEST_FORMAT",
    "HEXAGON_GGML_BACKEND",
    "HEXAGON_GGML_SERVE_SCHEMA",
    "I64_MAX",
    "I64_MIN",
    "IGNORED_EXPORT_FILES",
    "U64_MAX",
    "parse_manifest_i64",
    "parse_manifest_u64",
    "parse_positive_int",
]
