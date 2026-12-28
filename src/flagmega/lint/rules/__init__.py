# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Built-in lint rule pack assembly."""

from __future__ import annotations

from flagmega.lint.core.registry import RuleRegistry
from flagmega.lint.rules.arch import register_rules as register_arch_rules
from flagmega.lint.rules.budgets import register_rules as register_budget_rules
from flagmega.lint.rules.static import register_rules as register_static_rules
from flagmega.lint.rules.style import register_rules as register_style_rules
from flagmega.lint.rules.taxonomy import register_rules as register_taxonomy_rules


def register_builtin_rules(registry: RuleRegistry) -> RuleRegistry:
    """Register all built-in lint packs in canonical reporting order."""
    register_arch_rules(registry)
    register_taxonomy_rules(registry)
    register_static_rules(registry)
    register_style_rules(registry)
    register_budget_rules(registry)
    return registry


__all__ = ["register_builtin_rules"]
