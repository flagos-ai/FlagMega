# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Budget and debt-ratchet lint rule pack registration."""

from __future__ import annotations

from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.rules.budgets.limits import (
    DEBT_RATCHET,
    FILE_SIZE,
    SURFACE_CAP,
    run_debt_ratchet,
    run_file_size,
    run_surface_cap,
)

BUDGET_RULES: tuple[LintRule, ...] = (
    LintRule(FILE_SIZE, "budget", run_file_size, changed_scope="path_or_dir"),
    LintRule(SURFACE_CAP, "budget", run_surface_cap, changed_scope="global"),
    LintRule(DEBT_RATCHET, "ratchet", run_debt_ratchet, is_ratchet=True, changed_scope="global"),
)


def register_rules(registry: RuleRegistry) -> None:
    registry.register_many(BUDGET_RULES)


__all__ = ["BUDGET_RULES", "register_rules"]
