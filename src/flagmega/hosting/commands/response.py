# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stable human/agent command-line interface for FlagMega."""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

from flagmega.lint.command import CLI_SCHEMA


def _ok(command: str, **fields: Any) -> dict[str, Any]:
    return {"schema": CLI_SCHEMA, "ok": True, "command": command, **fields}


def _json_value(value: Any) -> Any:
    """Convert frozen IR values to the stable, plain CLI JSON boundary."""

    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_value(item) for item in sorted(value, key=repr)]
    if isinstance(value, Enum):
        return _json_value(value.value)
    if isinstance(value, Path):
        return str(value)
    to_data = getattr(value, "to_data", None)
    if callable(to_data):
        return _json_value(to_data())
    return value
