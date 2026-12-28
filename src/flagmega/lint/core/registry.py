# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative lint rule metadata and registry."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Literal

from flagmega.lint.core.context import LintContext
from flagmega.lint.core.sources import Finding

ChangedScope = Literal["path", "global", "path_or_dir"]


@dataclass(frozen=True)
class LintRule:
    """Self-describing lint rule descriptor registered by a rule pack."""

    id: str
    pack: str
    check: Callable[[LintContext], Iterator[Finding]]
    supports_ledger: bool = False
    is_ratchet: bool = False
    changed_scope: ChangedScope = "path"


class RuleRegistry:
    """Ordered registry of lint rules and packs."""

    def __init__(self) -> None:
        self._rules: dict[str, LintRule] = {}
        self._packs: list[str] = []

    def register(self, rule: LintRule) -> LintRule:
        if rule.id in self._rules:
            raise ValueError(f"Duplicate lint rule id: {rule.id!r}")
        if not rule.id.startswith(f"{rule.pack}/"):
            raise ValueError(f"Lint rule {rule.id!r} must start with pack prefix '{rule.pack}/'")
        self._rules[rule.id] = rule
        if rule.pack not in self._packs:
            self._packs.append(rule.pack)
        return rule

    def register_many(self, rules: Iterable[LintRule]) -> None:
        for rule in rules:
            self.register(rule)

    def get(self, rule_id: str) -> LintRule:
        return self._rules[rule_id]

    def rules(self) -> tuple[LintRule, ...]:
        return tuple(self._rules.values())

    def rule_ids(self) -> tuple[str, ...]:
        return tuple(self._rules.keys())

    def pack_names(self) -> tuple[str, ...]:
        return tuple(self._packs)

    def ledger_rule_ids(self) -> tuple[str, ...]:
        return tuple(rule.id for rule in self._rules.values() if rule.supports_ledger)

    def select(self, packs: Iterable[str] = (), rules: Iterable[str] = ()) -> tuple[LintRule, ...]:
        pack_filter = set(packs)
        rule_filter = set(rules)
        invalid = (pack_filter - set(self._packs)) | (rule_filter - set(self._rules))
        if invalid:
            raise ValueError("Unknown lint rules or packs: " + ", ".join(sorted(invalid)))
        return tuple(
            rule
            for rule in self._rules.values()
            if (not pack_filter or rule.pack in pack_filter)
            and (not rule_filter or rule.id in rule_filter)
        )


__all__ = ["ChangedScope", "LintRule", "RuleRegistry"]
