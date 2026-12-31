# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static safety checks for eval/exec, import-time environment reads, and C++ headers."""

from __future__ import annotations

import ast
import re
import shutil
import subprocess
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega.lint.core.ast_utils import dotted_member, import_aliases
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import FTT_DIRECTORY, SOURCE_DIRECTORY, Finding, PythonSource, cached_findings

SAFETY = "static/safety"
_NATIVE_HEADERS = FTT_DIRECTORY / "include"
_ABI_NATIVE_HEADERS = SOURCE_DIRECTORY / "abi/native/include"
_OP_CPP_ROOT = SOURCE_DIRECTORY / "compiler/ops"
_HEADER_GUARD = re.compile(r"^\s*#\s*(?:pragma\s+once\b|ifndef\s+[A-Za-z_]\w*)", re.MULTILINE)


def _iter_native_headers(repo_root: Path) -> Iterator[Path]:
    for header_root in (repo_root / _NATIVE_HEADERS, repo_root / _ABI_NATIVE_HEADERS):
        if header_root.is_dir():
            yield from sorted(header_root.rglob("*.h"))
    ops_root = repo_root / _OP_CPP_ROOT
    if ops_root.is_dir():
        for include_dir in sorted(ops_root.glob("*/codegen/cpp/include")):
            yield from sorted(include_dir.rglob("*.h"))


class _EnvironmentReads(ast.NodeVisitor):
    def __init__(self, modules: set[str], names: Mapping[str, str]) -> None:
        self.modules = modules
        self.names = names
        self.lines: set[int] = set()

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)
        for parameter in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                          node.args.vararg, node.args.kwarg):
            if parameter is not None and parameter.annotation is not None:
                self.visit(parameter.annotation)
        if node.returns is not None:
            self.visit(node.returns)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for expr in (*node.args.defaults, *node.args.kw_defaults):
            if expr is not None:
                self.visit(expr)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if dotted_member(node, self.modules, self.names) in {"environ", "environb", "getenv", "getenvb"}:
            self.lines.add(node.lineno)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.names:
            self.lines.add(node.lineno)


def _check_python(source: PythonSource) -> Iterator[Finding]:
    if source.path.parts[:3] == ("compiler", "core", "codegen") and re.search(r"\b(?:eval|exec)\b", source.text):
        modules, names = import_aliases(source.tree, "builtins", {"eval", "exec"})
        names.update({"eval": "eval", "exec": "exec"})
        for node in ast.walk(source.tree):
            if isinstance(node, ast.Call) and dotted_member(node.func, modules, names) in {"eval", "exec"}:
                yield source.finding(SAFETY, node.lineno, "Codegen must not call eval or exec")
    if ((source.path.parts[0] == "ir"
         or source.path.parts[:3] in {("compiler", "core", "passes"), ("compiler", "core", "codegen")}
         or source.path.parts[:2] == ("compiler", "targets"))
            and re.search(r"\b(?:environb?|getenvb?)\b", source.text)):
        modules, names = import_aliases(source.tree, "os", {"environ", "environb", "getenv", "getenvb"})
        reader = _EnvironmentReads(modules, names)
        reader.visit(source.tree)
        for line in reader.lines:
            yield source.finding(SAFETY, line, "Read process environment inside a function")


def check_safety(
    sources: Mapping[str, PythonSource], repo_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    scoped = (
        source for source in sources.values()
        if source.path.parts[0] == "ir"
        or source.path.parts[:3] in {("compiler", "core", "passes"), ("compiler", "core", "codegen")}
        or source.path.parts[:2] == ("compiler", "targets")
    )
    yield from cached_findings(repo_root, "static-safety", scoped, _check_python, Path(__file__))
    for header in _iter_native_headers(repo_root):
        if not _HEADER_GUARD.search(header.read_text(encoding="utf-8")):
            yield Finding(SAFETY, header.relative_to(repo_root).as_posix(), 1, "C++ header has no include guard")
    formatter = shutil.which("clang-format")
    if formatter is not None:
        for path in sorted(changed):
            if path.suffix not in {".h", ".cpp"}:
                continue
            result = subprocess.run(
                [formatter, "--dry-run", "--Werror", str(path)], cwd=repo_root, capture_output=True,
                text=True, check=False, timeout=30,
            )
            if result.returncode:
                yield Finding(SAFETY, path.as_posix(), 1, result.stderr.strip() or "clang-format check failed")


def run_safety(ctx: LintContext) -> Iterator[Finding]:
    yield from check_safety(ctx.sources, ctx.repo_root, ctx.changed)


__all__ = ["SAFETY", "check_safety", "run_safety"]
