# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic source checks shared by the CLI and optimization gates."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from flagmega.lint.core.registry import RuleRegistry
from flagmega.lint.core.runner import LINT_SCHEMA
from flagmega.lint.core.runner import evaluate_lint_gate as _evaluate_lint_gate
from flagmega.lint.core.sources import find_repo_root
from flagmega.lint.rules import register_builtin_rules

DEFAULT_REGISTRY = register_builtin_rules(RuleRegistry())
RULES = DEFAULT_REGISTRY.rule_ids()
PACKS = DEFAULT_REGISTRY.pack_names()


def evaluate_lint_gate(
    repo_root: Path | None = None,
    *,
    packs: Iterable[str] = (),
    rules: Iterable[str] = (),
    changed_only: bool = False,
) -> dict[str, Any]:
    """Run selected built-in lint rules and return a stable, JSON-ready gate receipt."""
    return _evaluate_lint_gate(
        repo_root,
        registry=DEFAULT_REGISTRY,
        packs=packs,
        rules=rules,
        changed_only=changed_only,
    )


__all__ = [
    "DEFAULT_REGISTRY",
    "LINT_SCHEMA",
    "PACKS",
    "RULES",
    "evaluate_lint_gate",
    "find_repo_root",
]
