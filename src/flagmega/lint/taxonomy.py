# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Operator-category placement and renderer dependency checks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from flagmega.codegen.categories import KERNEL_FAMILY_CATEGORIES, OP_CATEGORY_SET
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource

_RULE = "arch/module-hygiene"
_TRITON = "codegen/triton"
_TRITON_FILES = {
    "__init__.py", "backend.py", "cost_model.py", "implementation.py", "kernel_call_renderers.py",
    "lowering.py", "module.py.jinja", "programs.py.jinja", "registry.py", "renderer.py",
    "selection.py", "templates.py", "tir_package.py",
}
_TRITON_PACKAGES = {
    "candidates", "catalogs", "descriptors", "entrypoints", "families", "formats",
    "kernels", "layout", "microkernels", "programs", "renderers",
}
_RENDERERS = "flagmega.codegen.triton.renderers"
_LEVELS = {
    category: level
    for level, categories in enumerate((
        ("common",),
        ("distributed",),
        ("tensor", "elementwise"),
        ("quantized", "norm"),
        ("matmul", "attention", "recurrent", "moe", "residual", "embedding", "sampling"),
    ))
    for category in categories
}
_CATEGORY_ROOTS = {
    f"{_TRITON}/renderers": {"__init__.py", "common.py"},
    f"{_TRITON}/candidates": {"__init__.py", "core.py", "nvidia_decode.py", "workspaces.py"},
    f"{_TRITON}/catalogs": {
        "__init__.py", "core.py", "portable.py", "specification.py", "ascend_model.py",
        "corex_model.py", "nvidia_models.py", "sm120_model.py",
    },
    f"{_TRITON}/microkernels": {"__init__.py", "core.py", "materialization.py", "selection.py"},
    "ir/ops/nn": {"__init__.py"},
    "passes/graph": {"__init__.py"},
}
_OLD_ROOTS = (f"{_TRITON}/abi", "codegen/cpp/kernels", "ir/ops/ftt", "rules/ftt", "targets/nvidia/ops")


def _finding(root: Path, path: Path, message: str) -> Finding:
    return Finding(_RULE, (SOURCE_DIRECTORY / path.relative_to(root)).as_posix(), 1, message)


def _live_dirs(path: Path) -> set[Path]:
    if not path.is_dir():
        return set()
    return {item for item in path.iterdir() if item.is_dir() and any(
        file.is_file() and file.suffix not in {".pyc", ".pyo"} for file in item.rglob("*")
    )}


def _catalog_layout(root: Path) -> Iterator[Finding]:
    for name, allowed in _CATEGORY_ROOTS.items():
        base = root / name
        for directory in sorted(_live_dirs(base)):
            if directory.name not in OP_CATEGORY_SET:
                yield _finding(root, directory, "Expected an operator category directory")
        for path in sorted(base.glob("*.py")):
            if path.name not in allowed:
                yield _finding(root, path, "Place operator modules under their category")
    for name in _OLD_ROOTS:
        for path in sorted((root / name).rglob("*")):
            if path.is_file() and path.suffix not in {".pyc", ".pyo"}:
                yield _finding(root, path, "Obsolete operator directory")
    base = root / _TRITON
    for directory in sorted(_live_dirs(base)):
        if directory.name not in _TRITON_PACKAGES:
            yield _finding(root, directory, "Unexpected Triton package directory")
    if base.is_dir():
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name not in _TRITON_FILES:
                yield _finding(root, file, "Put new Triton implementation modules in a backend package")


def _kernel_layout(root: Path) -> Iterator[Finding]:
    for name in (f"{_TRITON}/kernels", "codegen/cpp/templates/kernels"):
        base = root / name
        if not base.is_dir():
            continue
        for file in sorted(base.iterdir()):
            if file.is_file() and file.name != "__init__.py":
                yield _finding(root, file, "Place kernel templates under their operator category")
        for directory in sorted(_live_dirs(base)):
            category = directory.name
            if category == "_shared":
                continue
            if category not in OP_CATEGORY_SET:
                yield _finding(root, directory, "Expected an operator category directory")
            for family in sorted(_live_dirs(directory)):
                if KERNEL_FAMILY_CATEGORIES.get(family.name) != category:
                    yield _finding(root, family, f"Kernel family {family.name!r} is outside its registered category")
            for file in sorted(directory.iterdir()):
                if file.is_file() and file.name != "__init__.py":
                    yield _finding(root, file, "Place kernel templates under their family")


def _renderer_edges(sources: Mapping[str, PythonSource]) -> Iterator[Finding]:
    renderers = {name: source for name, source in sources.items()
                 if name == _RENDERERS or name.startswith(_RENDERERS + ".")}
    modules = set(sources)
    graph: TopologicalSorter[str] = TopologicalSorter()
    for name, source in renderers.items():
        caller = name.removeprefix(_RENDERERS + ".").split(".")[0]
        for edge in source.imports:
            target = edge.resolve(modules)
            if target == "flagmega.codegen.triton.kernel_call_renderers":
                yield source.finding(_RULE, edge.line, "Renderer must not depend on its facade")
            if not target.startswith(_RENDERERS + "."):
                continue
            callee = target.removeprefix(_RENDERERS + ".").split(".")[0]
            if name == _RENDERERS or not (
                caller == callee != "common" or _LEVELS.get(callee, 99) < _LEVELS.get(caller, -1)
            ):
                yield source.finding(_RULE, edge.line, f"Renderer category edge {caller} -> {callee} is forbidden")
            if target not in renderers:
                yield source.finding(_RULE, edge.line, f"Renderer dependency {target} does not exist")
            graph.add(name, target)
    try:
        graph.prepare()
    except CycleError as error:
        cycle = error.args[1]
        yield renderers[cycle[0]].finding(_RULE, 1, "Renderer import cycle: " + " -> ".join(cycle))


def check_taxonomy(sources: Mapping[str, PythonSource], source_root: Path) -> Iterator[Finding]:
    yield from _catalog_layout(source_root)
    yield from _kernel_layout(source_root)
    yield from _renderer_edges(sources)
    for source in sources.values():
        if source.path.as_posix().startswith(f"{_TRITON}/catalogs/") and len(source.text.splitlines()) >= 400:
            yield source.finding(_RULE, 400, "Catalog modules must have fewer than 400 lines")
