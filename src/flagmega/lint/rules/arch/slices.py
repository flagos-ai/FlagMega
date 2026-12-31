# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative subsystem slice-boundary, mechanism-purity, and colocated-test gates."""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from fnmatch import fnmatchcase
from pathlib import Path

from flagmega.lint.core.ast_utils import docstring_nodes
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding, PythonSource
from flagmega.lint.rules.arch.slice_contracts import SUBSYSTEM_CONTRACTS, SubsystemBoundaryContract

MODULE_SLICE_BOUNDARIES = "arch/module-slice-boundaries"


def _path_matches_scope(rel_posix: str, scope: str) -> bool:
    if scope.endswith(".py"):
        return rel_posix == scope
    return rel_posix == scope or rel_posix.startswith(f"{scope}/")


def _matching_forbidden(
    contract: SubsystemBoundaryContract,
    sub_rel: str,
) -> tuple[str, frozenset[str]] | None:
    """Find the most specific matching ``forbidden_imports`` entry for ``sub_rel``."""
    best_scope = ""
    best_rules: frozenset[str] | None = None
    for scope, forbidden in contract.forbidden_imports.items():
        if (sub_rel == scope or sub_rel.startswith(f"{scope}/")) and len(scope) > len(best_scope):
            best_scope = scope
            best_rules = forbidden
    if best_rules is None:
        return None
    return best_scope, best_rules


def _matches_sub_target(target_rel: str, item: str) -> bool:
    return target_rel == item or target_rel.startswith(f"{item}/")


def _check_imports(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
    modules: set[str],
) -> Iterator[Finding]:
    parts = source.path.parts
    if len(parts) < 3 or parts[0] != contract.subsystem:
        return
    sub_rel = "/".join(parts[1:-1])
    matched = _matching_forbidden(contract, sub_rel)
    if matched is None:
        return
    scope, forbidden = matched
    rel_posix = source.path.as_posix()
    exempt = contract.bootstrap_exemptions.get(rel_posix, frozenset())
    prefix = f"flagmega.{contract.subsystem}."
    internal_forbidden = tuple(item for item in forbidden if "." not in item)
    external_forbidden = tuple(item for item in forbidden if "." in item)
    for edge in source.imports:
        target = edge.resolve(modules)
        if target.startswith(prefix):
            target_rel = target[len(prefix):].replace(".", "/")
            if any(_matches_sub_target(target_rel, item) for item in exempt):
                continue
            hit = next((item for item in internal_forbidden if _matches_sub_target(target_rel, item)), None)
            if hit is not None:
                kind = "feature slice" if hit in contract.feature_slices else "forbidden subpackage"
                yield source.finding(
                    MODULE_SLICE_BOUNDARIES,
                    edge.line,
                    f"{contract.subsystem}/{scope} must not import {kind} {target}",
                )
        elif any(target == item or target.startswith(f"{item}.") for item in external_forbidden):
            yield source.finding(
                MODULE_SLICE_BOUNDARIES,
                edge.line,
                f"{contract.subsystem}/{scope} must not import business schema {target}",
            )


def _check_tokens(
    contract: SubsystemBoundaryContract,
    source: PythonSource,
) -> Iterator[Finding]:
    rel_posix = source.path.as_posix()
    is_bootstrap = rel_posix in contract.bootstrap_exemptions
    tokens: list[str] = []
    for scope, scoped_tokens in contract.forbidden_tokens.items():
        if is_bootstrap and not scope.endswith(".py"):
            continue
        if _path_matches_scope(rel_posix, scope):
            tokens.extend(scoped_tokens)
    if not tokens:
        return
    docs = docstring_nodes(source.tree)
    reported: set[tuple[int, str]] = set()
    for node in ast.walk(source.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node not in docs:
            value = node.value
        elif isinstance(node, ast.Name):
            value = node.id
        elif isinstance(node, ast.Attribute):
            value = node.attr
        else:
            continue
        for token in tokens:
            if token in value:
                key = (node.lineno, token)
                if key not in reported:
                    reported.add(key)
                    yield source.finding(
                        MODULE_SLICE_BOUNDARIES,
                        node.lineno,
                        f"Generic core {rel_posix} must not hardcode business/model token {token!r}",
                    )


def check_module_slice_boundaries(
    repo_root: Path,
    sources: Mapping[str, PythonSource],
    paths: tuple[Path, ...],
) -> Iterator[Finding]:
    """Enforce declarative core/slice DAG, purity, barrel, and colocated-test contracts."""
    modules = set(sources)
    source_root = repo_root / SOURCE_DIRECTORY
    for contract in SUBSYSTEM_CONTRACTS:
        for barrel in contract.retired_compat_barrels:
            if (source_root / barrel).is_file():
                yield Finding(
                    MODULE_SLICE_BOUNDARIES,
                    (SOURCE_DIRECTORY / barrel).as_posix(),
                    1,
                    f"Retired compatibility forwarding barrel {barrel} must not be reintroduced",
                )
        if contract.colocated_tests:
            flat_dirs = (contract.subsystem, *contract.retired_flat_test_dirs)
            for flat_name in flat_dirs:
                flat_tests = repo_root / "tests" / flat_name
                if flat_tests.is_dir() and any(
                    child.is_file() and child.suffix == ".py" for child in flat_tests.rglob("*.py")
                ):
                    yield Finding(
                        MODULE_SLICE_BOUNDARIES,
                        f"tests/{flat_name}",
                        1,
                        f"Place {contract.subsystem} unit tests under "
                        f"src/flagmega/{contract.subsystem}/<module>/tests/, not flat tests/{flat_name}/",
                    )
        for path in paths:
            rel_posix = path.as_posix()
            for scope, patterns in contract.forbidden_file_patterns.items():
                if _path_matches_scope(rel_posix, scope) and any(
                    fnmatchcase(path.name, pattern) for pattern in patterns
                ):
                    yield Finding(
                        MODULE_SLICE_BOUNDARIES,
                        (SOURCE_DIRECTORY / path).as_posix(),
                        1,
                        f"High-level module {path.name!r} does not belong under {scope}/",
                    )
        for source in sources.values():
            if source.path.parts[0] != contract.subsystem:
                continue
            yield from _check_imports(contract, source, modules)
            yield from _check_tokens(contract, source)


def run_module_slice_boundaries(ctx: LintContext) -> Iterator[Finding]:
    yield from check_module_slice_boundaries(ctx.repo_root, ctx.sources, ctx.paths)


__all__ = [
    "MODULE_SLICE_BOUNDARIES",
    "SUBSYSTEM_CONTRACTS",
    "SubsystemBoundaryContract",
    "check_module_slice_boundaries",
    "run_module_slice_boundaries",
]
