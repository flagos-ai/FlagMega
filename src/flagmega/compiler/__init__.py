# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega staged compiler package."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flagmega.compiler.core.driver import (
        CompiledBucket,
        Compiler,
        CompileResult,
        MultiBucketCompileResult,
    )
    from flagmega.compiler.core.options import CompileOptions

_DRIVER_EXPORTS = frozenset({
    "CompileResult",
    "CompiledBucket",
    "Compiler",
    "MultiBucketCompileResult",
})


def __getattr__(name: str):
    if name in _DRIVER_EXPORTS:
        from flagmega.compiler.core import driver

        value = getattr(driver, name)
        globals()[name] = value
        return value
    if name == "CompileOptions":
        from flagmega.compiler.core.options import CompileOptions

        globals()[name] = CompileOptions
        return CompileOptions
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CompileOptions",
    "CompileResult",
    "CompiledBucket",
    "Compiler",
    "MultiBucketCompileResult",
]
