# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared AST and template-path inspection primitives for lint rules."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path

FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
BRANCH_NODES = (ast.If, ast.IfExp, ast.While, ast.Assert, ast.comprehension, ast.match_case)


def name_of(node: ast.AST) -> str | None:
    """Return the bare identifier for an AST Name or Attribute node."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def import_aliases(tree: ast.AST, module: str, names: set[str]) -> tuple[set[str], dict[str, str]]:
    """Collect module and member import aliases bound for ``module``."""
    modules = {module}
    members: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.asname or alias.name for alias in node.names if alias.name == module)
        elif isinstance(node, ast.ImportFrom) and node.module == module and not node.level:
            members.update({alias.asname or alias.name: alias.name for alias in node.names if alias.name in names})
    return modules, members


def dotted_member(node: ast.AST, modules: set[str], names: Mapping[str, str]) -> str | None:
    """Resolve a direct member reference or ``<module>.<attr>`` access."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
        return node.attr
    return None


def environment_mutations(tree: ast.AST) -> Iterator[int]:
    """Yield line numbers where a Python module mutates ``os.environ``."""
    modules, names = import_aliases(tree, "os", {"environ", "environb", "putenv", "unsetenv"})
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = node.func
            if dotted_member(callee, modules, names) in {"putenv", "unsetenv"}:
                yield node.lineno
            if (
                isinstance(callee, ast.Attribute)
                and dotted_member(callee.value, modules, names) in {"environ", "environb"}
                and callee.attr in {"update", "clear", "pop", "popitem", "setdefault", "__setitem__", "__delitem__"}
            ):
                yield node.lineno
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
            targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else (node.target,)
            for target in targets:
                value = target.value if isinstance(target, ast.Subscript) else target
                if dotted_member(value, modules, names) in {"environ", "environb"}:
                    yield node.lineno


def docstring_nodes(tree: ast.AST) -> set[ast.AST]:
    """Return AST Constant nodes that serve as module, class, or function docstrings."""
    docs: set[ast.AST] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, *FUNCTION_NODES)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(
                first.value.value, str,
            ):
                docs.add(first.value)
    return docs


def branch_terms(node: ast.AST) -> Iterator[ast.AST]:
    """Yield every AST node inside the condition/guard expression of a branch."""
    if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
        yield from ast.walk(node.test)
    elif isinstance(node, ast.comprehension):
        for test in node.ifs:
            yield from ast.walk(test)
    elif isinstance(node, ast.match_case):
        yield from ast.walk(node.pattern)
        if node.guard is not None:
            yield from ast.walk(node.guard)


def template_root(path: Path, codegen: Path) -> Path:
    """Return the Jinja template search root owning ``path`` under ``codegen``."""
    return next(
        (root for root in (codegen / "triton", codegen / "cpp/templates") if path.is_relative_to(root)), codegen,
    )


def template_logical_key(path: Path) -> tuple[str, str] | None:
    """Map a source-relative ``.jinja`` path to ``(backend, logical_template_name)``."""
    parts = path.parts
    if len(parts) >= 5 and parts[:4] == ("compiler", "core", "codegen", "triton"):
        return "triton", Path(*parts[4:]).as_posix()
    if len(parts) >= 6 and parts[:5] == ("compiler", "core", "codegen", "cpp", "templates"):
        return "cpp", Path(*parts[5:]).as_posix()
    if len(parts) >= 7 and parts[:2] == ("compiler", "ops") and parts[3] == "codegen" and parts[5] == "templates":
        category = parts[2]
        backend = parts[4]
        rest = parts[6:]
        if backend == "triton":
            if rest[0] == "_synthesized" and len(rest) >= 2:
                return "triton", f"families/templates/{Path(*rest[1:]).as_posix()}"
            return "triton", f"kernels/{category}/{Path(*rest).as_posix()}"
        if backend == "cpp" and rest[0] in {"kernels", "shared"} and len(rest) >= 2:
            return "cpp", f"{rest[0]}/{category}/{Path(*rest[1:]).as_posix()}"
    return None


__all__ = [
    "BRANCH_NODES",
    "FUNCTION_NODES",
    "branch_terms",
    "docstring_nodes",
    "dotted_member",
    "environment_mutations",
    "import_aliases",
    "name_of",
    "template_logical_key",
    "template_root",
]
