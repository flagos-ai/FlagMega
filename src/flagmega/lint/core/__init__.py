# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core engine, source scanning, shared AST/vocab primitives, and debt ledger."""

from __future__ import annotations

from flagmega.lint.core.cache import ParseCache
from flagmega.lint.core.context import LintContext
from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.core.runner import LINT_SCHEMA, evaluate_lint_gate
from flagmega.lint.core.sources import (
    SOURCE_DIRECTORY,
    SPDX,
    Finding,
    Import,
    PythonSource,
    cached_findings,
    changed_paths,
    collect_source_paths,
    find_repo_root,
    git,
    imports,
    is_colocated_test,
    line_count,
    source_cache,
)

__all__ = [
    "Finding",
    "Import",
    "LINT_SCHEMA",
    "LintContext",
    "LintRule",
    "ParseCache",
    "PythonSource",
    "RuleRegistry",
    "SOURCE_DIRECTORY",
    "SPDX",
    "cached_findings",
    "changed_paths",
    "collect_source_paths",
    "evaluate_lint_gate",
    "find_repo_root",
    "git",
    "imports",
    "is_colocated_test",
    "line_count",
    "source_cache",
]
