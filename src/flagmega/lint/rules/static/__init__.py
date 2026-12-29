# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Static analysis lint rule pack registration."""

from __future__ import annotations

from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.rules.static.jinja import JINJA_AST, run_jinja
from flagmega.lint.rules.static.safety import SAFETY, run_safety
from flagmega.lint.rules.static.stubs import STUBS_AND_TYPES, run_stubs_and_types

STATIC_RULES: tuple[LintRule, ...] = (
    LintRule(JINJA_AST, "static", run_jinja),
    LintRule(STUBS_AND_TYPES, "static", run_stubs_and_types),
    LintRule(SAFETY, "static", run_safety),
)


def register_rules(registry: RuleRegistry) -> None:
    registry.register_many(STATIC_RULES)


__all__ = ["STATIC_RULES", "register_rules"]
