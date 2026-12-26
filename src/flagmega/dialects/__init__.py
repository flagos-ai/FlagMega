# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Built-in extension dialects."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DialectSpec:
    name: str
    ops_module: str
    rules_module: str | None = None


BUILTIN_DIALECTS: tuple[DialectSpec, ...] = ()
