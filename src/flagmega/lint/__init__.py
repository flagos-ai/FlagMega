# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic source checks shared by the CLI and optimization gates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flagmega.lint.architecture import (
    CORE_PURITY,
    PLUGIN_ISOLATION,
    RUNTIME_ISOLATION,
    check_plugins,
    check_purity,
    check_runtime,
)
from flagmega.lint.hygiene import MODULE_HYGIENE, check_hygiene
from flagmega.lint.layers import LAYER_DAG, check_layers
from flagmega.lint.safety import SAFETY, check_safety
from flagmega.lint.sources import SOURCE_DIRECTORY, Finding, PythonSource, changed_paths, find_repo_root, source_cache
from flagmega.lint.static import JINJA_AST, STUBS_AND_TYPES, check_jinja, check_stubs_and_types
from flagmega.lint.style import STYLE, check_style

__all__ = ["LINT_SCHEMA", "PACKS", "RULES", "evaluate_lint_gate", "find_repo_root"]

LINT_SCHEMA = "flagmega.lint/v1"
RULES = (
    LAYER_DAG, CORE_PURITY, PLUGIN_ISOLATION, RUNTIME_ISOLATION, MODULE_HYGIENE,
    JINJA_AST, STUBS_AND_TYPES, SAFETY, STYLE,
)
PACKS = ("arch", "static", "style")
_PYTHON_RULES = set(RULES) - {JINJA_AST, STYLE}


def _selected_rules(packs: Iterable[str], rules: Iterable[str]) -> tuple[str, ...]:
    pack_filter = set(packs)
    rule_filter = set(rules)
    invalid = (pack_filter - set(PACKS)) | (rule_filter - set(RULES))
    if invalid:
        raise ValueError("Unknown lint rules or packs: " + ", ".join(sorted(invalid)))
    return tuple(rule for rule in RULES if (not pack_filter or rule.split("/")[0] in pack_filter)
                 and (not rule_filter or rule in rule_filter))


def _read_sources(root: Path) -> tuple[dict[str, PythonSource], list[Finding]]:
    sources = {}
    failures = []
    cache = source_cache(root.parents[1])
    for file in sorted(root.rglob("*.py")):
        try:
            source = PythonSource.read(file, root, cache)
        except (OSError, UnicodeError, SyntaxError, ImportError) as error:
            path = SOURCE_DIRECTORY / file.relative_to(root)
            failures.append(Finding(SAFETY, path.as_posix(), getattr(error, "lineno", None) or 1, str(error)))
        else:
            sources[source.module] = source
    cache.save()
    return sources, failures


def _check(root: Path, rules: tuple[str, ...], changed: set[Path]) -> Iterator[Finding]:
    source_root = root / SOURCE_DIRECTORY
    sources, failures = _read_sources(source_root) if _PYTHON_RULES.intersection(rules) else ({}, [])
    yield from failures
    checks = {
        LAYER_DAG: lambda: check_layers(sources),
        CORE_PURITY: lambda: check_purity(sources, source_root),
        PLUGIN_ISOLATION: lambda: check_plugins(sources),
        RUNTIME_ISOLATION: lambda: check_runtime(sources),
        MODULE_HYGIENE: lambda: check_hygiene(sources, source_root, changed),
        JINJA_AST: lambda: check_jinja(root),
        STUBS_AND_TYPES: lambda: check_stubs_and_types(sources, root, changed),
        SAFETY: lambda: check_safety(sources, root, changed),
        STYLE: lambda: check_style(root, changed),
    }
    for rule in rules:
        yield from checks[rule]()


def evaluate_lint_gate(
    repo_root: Path | None = None, *, packs: Iterable[str] = (), rules: Iterable[str] = (),
    changed_only: bool = False,
) -> dict[str, Any]:
    """Run selected rules and return a stable, JSON-ready gate receipt.

    Changed-only mode limits reported findings to edited paths. Architecture
    rules still inspect the full source tree so cross-file checks have context.
    """
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    selected = _selected_rules(packs, rules)
    if not (root / SOURCE_DIRECTORY).is_dir():
        findings = [Finding(SAFETY, SOURCE_DIRECTORY.as_posix(), 1, "Compiler source directory is missing")]
    else:
        changed = changed_paths(root)
        findings = sorted(set(_check(root, selected, changed)))
        if changed_only:
            findings = [finding for finding in findings if Path(finding.path) in changed]
    return {
        "schema": LINT_SCHEMA,
        "ok": not findings,
        "summary": f"{len(findings)} lint finding(s) across {len(selected)} rule(s)",
        "rules": list(selected),
        "findings": [asdict(finding) for finding in findings],
    }
