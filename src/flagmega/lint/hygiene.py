# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check module names, reviewed relocations and source layout."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path

from flagmega._module_relocations import (
    _INTERMEDIATE_RUNTIME_ALIASES,
    _SHADOWED_MODULE_RELOCATIONS,
    _TRANSITIVE_MODULE_ALIASES,
    RELOCATED_MODULE_ALIASES,
)
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, imports
from flagmega.lint.taxonomy import check_taxonomy

MODULE_HYGIENE = "arch/module-hygiene"
_LEGACY_MODULES = (
    RELOCATED_MODULE_ALIASES.keys() | _TRANSITIVE_MODULE_ALIASES.keys() | _INTERMEDIATE_RUNTIME_ALIASES.keys()
)
_FACADE_LIMITS = {
    "ir/functional.py": 200,
    "pattern_match/functional.py": 200,
    "runtime/module.py": 150,
    "runtime/cpp_module.py": 100,
    "passes/tir/bufferize/planner.py": 300,
    "passes/functions/distributed_boundary_layout.py": 150,
    "codegen/triton/programs/pipeline_source.py": 150,
    "codegen/triton/kernel_call_renderers.py": 250,
}
_MAX_MODULE_LINES = 2500
_CALLABLE_EXPORTS = {
    "flagmega.ir.dim_expr",
    "flagmega.ir.execution_mesh",
    "flagmega.ir.fusion",
    "flagmega.ir.memory_effect",
    "flagmega.ir.types.data_type",
}
_TEMPLATE_IMPORT = re.compile(
    r"^[ \t]*((?:from[ \t]+[\w.]+[ \t]+import|import)[ \t]+(?:\([^)]*\)|(?:\\\n|[^\n;#])+))",
    re.MULTILINE,
)
_JINJA_TAG = re.compile(r"(?P<expression>\{\{.*?\}\})|\{%.*?%\}|\{#.*?#\}", re.DOTALL)


def _package_bindings(source: PythonSource) -> Iterator[tuple[int, str, str | None]]:
    pending = list(source.tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node.lineno, node.name, None
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                yield node.lineno, bound, alias.name if alias.asname else bound
        elif isinstance(node, ast.ImportFrom):
            edges = imports(node, source.module)
            for alias, edge in zip(node.names, edges, strict=True):
                yield node.lineno, alias.asname or alias.name, edge.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
            for target in targets:
                for name in ast.walk(target):
                    if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                        yield node.lineno, name.id, None
        else:
            pending.extend(child for child in ast.iter_child_nodes(node)
                           if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)))


def _check_shadows(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    children = defaultdict(set)
    for module in sources:
        parent, _, name = module.rpartition(".")
        children[parent].add(name)
    for source in sources.values():
        if not source.is_package or source.module not in children:
            continue
        for line, name, origin in _package_bindings(source):
            child = f"{source.module}.{name}"
            if name in children[source.module] and child not in _CALLABLE_EXPORTS and origin != child:
                yield source.finding(MODULE_HYGIENE, line, f"Package binding shadows submodule {child}")


def _check_relocations(source_root: Path) -> Iterator[Finding]:
    canonical = RELOCATED_MODULE_ALIASES
    transitive = _TRANSITIVE_MODULE_ALIASES
    relocation_path = (SOURCE_DIRECTORY / "_module_relocations.py").as_posix()
    if (len(set(canonical.values())) != len(canonical) or len(set(transitive.values())) != len(transitive)
            or canonical.keys() & transitive.keys() or not set(transitive.values()) <= set(canonical.values())):
        yield Finding(MODULE_HYGIENE, relocation_path, 1, "Relocated module aliases are not one-to-one")
    intermediate = _INTERMEDIATE_RUNTIME_ALIASES
    if (intermediate.keys() & (canonical.keys() | transitive.keys())
            or any(old.removeprefix("flagmega.abi.") != new.removeprefix("flagmega.runtime.")
                   for old, new in intermediate.items())
            or set(intermediate.values()) != {
                name for name in canonical.values() if name.startswith("flagmega.runtime.triton_kernels.")
            }):
        yield Finding(MODULE_HYGIENE, relocation_path, 1, "Intermediate kernel aliases differ from the runtime move")
    for old, new in {**canonical, **transitive, **intermediate}.items():
        old_path = source_root.joinpath(*old.split(".")[1:])
        candidates = [old_path.with_suffix(".py")]
        if not new.startswith(old + "."):
            candidates.append(old_path / "__init__.py")
        for path in candidates:
            if path.is_file():
                rel = SOURCE_DIRECTORY / path.relative_to(source_root)
                yield Finding(MODULE_HYGIENE, rel.as_posix(), 1, f"Disk shim for relocated module {old}")


def _legacy_name(name: str, parent: str | None, modules: set[str]) -> str | None:
    if parent is not None and name.rsplit(".", 1)[-1] in _SHADOWED_MODULE_RELOCATIONS.get(
        parent.removeprefix("flagmega."), {},
    ):
        return None
    if name in _LEGACY_MODULES:
        return name
    if parent in _LEGACY_MODULES and name not in modules:
        return parent
    return None


def _check_template_imports(path: Path, source_root: Path, modules: set[str]) -> Iterator[Finding]:
    relative = path.relative_to(source_root)
    package = ".".join(("flagmega", *relative.parts[:-1]))
    template = path.read_text(encoding="utf-8")
    if "flagmega." not in template and "from ." not in template:
        return
    text = _JINJA_TAG.sub(
        lambda match: ("_template_expression" if match["expression"] else "") + "\n" * match[0].count("\n"),
        template,
    )
    for match in _TEMPLATE_IMPORT.finditer(text):
        fragment = match[1].strip()
        if "flagmega" not in fragment and not fragment.startswith("from ."):
            continue
        line_offset = text.count("\n", 0, match.start())
        try:
            edges = tuple(imports(ast.parse(fragment), package))
        except (ImportError, SyntaxError) as error:
            yield Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + 1, str(error))
            continue
        for edge in edges:
            legacy = _legacy_name(edge.name, edge.parent, modules)
            if legacy is not None:
                yield Finding(MODULE_HYGIENE, (SOURCE_DIRECTORY / relative).as_posix(), line_offset + edge.line,
                              f"Use canonical imports for {legacy}")


def check_hygiene(
    sources: Mapping[str, PythonSource], source_root: Path, changed: set[Path],
) -> Iterator[Finding]:
    modules = set(sources)
    yield from _check_shadows(sources)
    yield from _check_relocations(source_root)
    for source in sources.values():
        for edge in source.imports:
            legacy = _legacy_name(edge.name, edge.parent, modules)
            if legacy is not None:
                yield source.finding(MODULE_HYGIENE, edge.line, f"Use canonical imports for {legacy}")
        cap = _FACADE_LIMITS.get(source.path.as_posix())
        if cap is None and SOURCE_DIRECTORY / source.path in changed:
            cap = _MAX_MODULE_LINES
        if cap is not None and (count := len(source.text.splitlines())) > cap:
            yield source.finding(MODULE_HYGIENE, cap + 1, f"Module has {count} lines and its limit is {cap}")
    for path in sorted(source_root.rglob("*.jinja")):
        yield from _check_template_imports(path, source_root, modules)
    yield from check_taxonomy(sources, source_root)
