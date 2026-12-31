# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Code style lint rule pack registration."""

from __future__ import annotations

from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.rules.style.ruff import STYLE, run_style

STYLE_RULES: tuple[LintRule, ...] = (
    LintRule(STYLE, "style", run_style),
)


def register_rules(registry: RuleRegistry) -> None:
    registry.register_many(STYLE_RULES)


__all__ = ["STYLE_RULES", "register_rules"]
