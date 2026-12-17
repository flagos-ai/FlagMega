# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Built-in dialect registration."""

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class DialectSpec:
    name: str
    ops_module: str
    rules_module: str | None = None


BUILTIN_DIALECTS = (
    DialectSpec("ftt", "flagmega.dialects.ftt.ops", "flagmega.dialects.ftt.rules"),
    DialectSpec("nvidia_sm90", "flagmega.dialects.nvidia_sm90.ops"),
    DialectSpec("quantized_hw", "flagmega.dialects.quantized_hw.ops"),
    DialectSpec("models", "flagmega.dialects.models.ops"),
)


def register_builtin_dialect_ops() -> None:
    for dialect in BUILTIN_DIALECTS:
        import_module(dialect.ops_module)


def register_builtin_dialects() -> None:
    register_builtin_dialect_ops()
    for dialect in BUILTIN_DIALECTS:
        if dialect.rules_module is not None:
            import_module(dialect.rules_module)
