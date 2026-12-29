# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate Protocol typing, SPDX license headers, and generated op stubs."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega.lint.core.ast_utils import FUNCTION_NODES, name_of
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, SPDX, Finding, PythonSource

STUBS_AND_TYPES = "static/stubs-and-types"
_CORE = ("io", "contracts", "abi", "hosting", "lint")


def _untyped_parameters(method: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = method.args
    positional = [*args.posonlyargs, *args.args]
    if (positional and positional[0].arg in {"self", "cls"}
            and all(name_of(decorator) != "staticmethod" for decorator in method.decorator_list)):
        positional.pop(0)
    missing = [arg.arg for arg in (*positional, *args.kwonlyargs, args.vararg, args.kwarg)
               if arg is not None and arg.annotation is None]
    if method.returns is None:
        missing.append("return value")
    return missing


def _untyped_methods(source: PythonSource) -> Iterator[Finding]:
    protocol_names = {"Protocol"}
    for node in source.tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in {"typing", "typing_extensions"}:
            protocol_names.update(alias.asname or alias.name for alias in node.names if alias.name == "Protocol")
    local_protocols: set[str] = set()
    for cls in source.tree.body:
        if not isinstance(cls, ast.ClassDef):
            continue
        bases = (base.value if isinstance(base, ast.Subscript) else base for base in cls.bases)
        if not any(name_of(base) in protocol_names | local_protocols for base in bases):
            continue
        local_protocols.add(cls.name)
        for method in cls.body:
            if isinstance(method, FUNCTION_NODES):
                missing = _untyped_parameters(method)
                if missing:
                    yield source.finding(
                        STUBS_AND_TYPES,
                        method.lineno,
                        f"{cls.name}.{method.name} lacks types for {', '.join(missing)}",
                    )


def check_stubs_and_types(
    sources: Mapping[str, PythonSource], repo_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    licensed = {path for path in changed if path.suffix == ".py"}
    for source in sources.values():
        if source.path.parts[0] in _CORE:
            licensed.add(SOURCE_DIRECTORY / source.path)
        if source.path.parts[0] == "contracts":
            yield from _untyped_methods(source)
    for path in sorted(licensed):
        with (repo_root / path).open(encoding="utf-8") as source_file:
            header = [source_file.readline().rstrip() for _ in range(6)]
        if SPDX not in header:
            yield Finding(STUBS_AND_TYPES, path.as_posix(), 1, f"Missing {SPDX}")
    if "flagmega.ir.functional" in sources:
        from flagmega.lint.rules.static.op_stubs import expected_stubs

        for path, expected in expected_stubs():
            file = repo_root / path
            if not file.is_file() or file.read_bytes() != expected:
                yield Finding(
                    STUBS_AND_TYPES, path.as_posix(), 1,
                    "Stale op stub. Run python scripts/generate_op_stubs.py --write.",
                )


def run_stubs_and_types(ctx: LintContext) -> Iterator[Finding]:
    yield from check_stubs_and_types(ctx.sources, ctx.repo_root, ctx.changed)


__all__ = ["STUBS_AND_TYPES", "check_stubs_and_types", "run_stubs_and_types"]
