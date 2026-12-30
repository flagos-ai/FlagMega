# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Taxonomy platform-placement, flat-file limit, and extension/partial rules."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

from flagmega.lint.core.ast_utils import template_logical_key
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding
from flagmega.lint.core.vocab import ALLOWED_VENDORS, NATIVE_SUFFIXES, PLATFORM_TOKENS, is_op_enumeration
from flagmega.lint.rules.taxonomy.naming import stem_of, tokens_of

PLATFORM_PLACEMENT = "taxonomy/platform-placement"
MAX_FLAT_FILES = "taxonomy/max-flat-files"
FILE_EXTENSION_AND_PARTIALS = "taxonomy/file-extension-and-partials"

_PLACEMENT_EXEMPTIONS = tuple(Path(path) for path in (
    "optimize/assets", "compiler/ops/matmul/codegen/triton/templates/sm90_pdl_gemv",
))
_NATIVE_ROOTS = tuple(Path(path) for path in (
    "abi/native/include", "compiler/core/codegen/triton/assets", "optimize/assets",
    "runtime/hal/hexagon/common", "runtime/native",
))
_PRIVATE_MODULES = frozenset({"__init__.py", "__main__.py", "_version.py"})
_TEMPLATE_TAG = re.compile(
    r"\{#.*?#\}|\{%[-+]?\s*raw\s*[-+]?%\}.*?\{%[-+]?\s*endraw\s*[-+]?%\}"
    r"|\{%[-+]?\s*(include|import|from|set)\s+(.*?)%\}",
    re.DOTALL,
)
_TEMPLATE_LITERAL = re.compile(r"""(['"])([^'"]+\.jinja)\1""")
_TEMPLATE_BINDING = re.compile(r"""^([a-zA-Z_]\w*)\s*=\s*(['"])([^'"]+\.jinja)\2\s*[-+]?\s*$""")
_TEMPLATE_NAME = re.compile(r"^[a-zA-Z_]\w*")


def _path_finding(rule: str, path: Path, message: str) -> Finding:
    return Finding(rule, (SOURCE_DIRECTORY / path).as_posix(), 1, message)


def check_platform_placement(paths: tuple[Path, ...]) -> Iterator[Finding]:
    vendors = frozenset(ALLOWED_VENDORS)
    for path in paths:
        if vendors.intersection(path.parts[:-1]) or any(path.is_relative_to(p) for p in _PLACEMENT_EXEMPTIONS):
            continue
        if tokens := PLATFORM_TOKENS.intersection(tokens_of(stem_of(path))):
            yield _path_finding(
                PLATFORM_PLACEMENT, path, "Place platform files under their vendor: " + ", ".join(sorted(tokens)),
            )


def check_max_flat_files(paths: tuple[Path, ...]) -> Iterator[Finding]:
    counts = Counter(path.parent for path in paths if path.suffix == ".py" and path.name != "__init__.py")
    for parent, count in counts.items():
        if count > 20 and not is_op_enumeration(parent.parts):
            yield _path_finding(MAX_FLAT_FILES, parent, f"Directory contains {count} direct Python modules (limit 20)")


def _is_native_asset(path: Path) -> bool:
    if any(path.is_relative_to(root) for root in _NATIVE_ROOTS):
        return True
    return len(path.parts) >= 6 and path.parts[:2] == ("compiler", "ops") and path.parts[3:6] == (
        "codegen", "cpp", "include",
    )


def _check_extensions(paths: tuple[Path, ...]) -> Iterator[Finding]:
    for path in paths:
        if path.suffix in NATIVE_SUFFIXES and not _is_native_asset(path):
            message = f"Extension {path.suffix} requires a native asset root"
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, message)
        elif path.suffix == ".md" and path.name != "README.md":
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Package Markdown files must be named README.md")
        elif path.suffix == ".py" and path.name.startswith("_") and path.name not in _PRIVATE_MODULES:
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Python module has a leading underscore")


def _template_key(path: Path) -> tuple[str, str]:
    key = template_logical_key(path)
    return key if key is not None else ("", path.as_posix())


def _referenced_templates(root: Path, templates: tuple[Path, ...]) -> set[tuple[str, str]]:
    referenced: set[tuple[str, str]] = set()
    bindings: dict[tuple[str, str], set[str]] = defaultdict(set)
    indirect: set[tuple[str, str, str]] = set()
    for path in templates:
        backend, logical = _template_key(path)
        text = (root / path).read_text(encoding="utf-8")
        for kind, expression in _TEMPLATE_TAG.findall(text):
            if not kind:
                continue
            if kind == "set":
                if binding := _TEMPLATE_BINDING.fullmatch(expression):
                    bindings[backend, binding[1]].add(binding[3])
                continue
            for _, name in _TEMPLATE_LITERAL.findall(expression):
                fragment = os.path.normpath(name).replace("\\", "/")
                if fragment != logical:
                    referenced.add((backend, fragment))
            if variable := _TEMPLATE_NAME.match(expression):
                indirect.add((backend, variable[0], logical))
    for backend, variable, logical in indirect:
        for name in bindings.get((backend, variable), ()):
            fragment = os.path.normpath(name).replace("\\", "/")
            if fragment != logical:
                referenced.add((backend, fragment))
    return referenced


def check_file_extension_and_partials(root: Path, paths: tuple[Path, ...]) -> Iterator[Finding]:
    yield from _check_extensions(paths)
    templates = tuple(path for path in paths if path.suffix == ".jinja")
    referenced = _referenced_templates(root, templates)
    variants = set(templates)
    for path in templates:
        backend, logical = _template_key(path)
        if backend == "triton" and logical.startswith("kernels/") and path.name == "local.py.jinja":
            yield _path_finding(
                FILE_EXTENSION_AND_PARTIALS, path,
                "Use portable.py.jinja instead of local.py.jinja for portable Triton kernels",
            )
        if backend == "cpp" and logical.startswith("kernels/") and path.name == "local.cpp.jinja":
            yield _path_finding(
                FILE_EXTENSION_AND_PARTIALS, path,
                "Use portable.cpp.jinja instead of local.cpp.jinja for portable C++ kernels",
            )
        if not path.name.startswith("_") or not path.name.endswith((".py.jinja", ".cpp.jinja")):
            continue
        if (backend, logical) not in referenced:
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, "Template partial is unreferenced")
        if path.with_name(path.name.lstrip("_")) in variants:
            message = "Template partial conflicts with a renderable variant"
            yield _path_finding(FILE_EXTENSION_AND_PARTIALS, path, message)


def run_platform_placement(ctx: LintContext) -> Iterator[Finding]:
    yield from check_platform_placement(ctx.paths)


def run_max_flat_files(ctx: LintContext) -> Iterator[Finding]:
    yield from check_max_flat_files(ctx.paths)


def run_file_extension_and_partials(ctx: LintContext) -> Iterator[Finding]:
    yield from check_file_extension_and_partials(ctx.source_root, ctx.paths)


__all__ = [
    "FILE_EXTENSION_AND_PARTIALS",
    "MAX_FLAT_FILES",
    "PLATFORM_PLACEMENT",
    "check_file_extension_and_partials",
    "check_max_flat_files",
    "check_platform_placement",
    "run_file_extension_and_partials",
    "run_max_flat_files",
    "run_platform_placement",
]
