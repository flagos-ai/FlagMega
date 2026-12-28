# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Unified rule execution engine for FlagMega lint gates."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flagmega.lint.core.context import LintContext
from flagmega.lint.core.ledger import apply_rule_exemptions
from flagmega.lint.core.registry import LintRule, RuleRegistry
from flagmega.lint.core.sources import SOURCE_DIRECTORY, Finding, changed_paths, find_repo_root

LINT_SCHEMA = "flagmega.lint/v1"
_MISSING_SOURCE_RULE = "static/safety"


def _run_rules(ctx: LintContext, registry: RuleRegistry, selected: tuple[LintRule, ...]) -> Iterator[Finding]:
    selected_ids = {rule.id for rule in selected}
    ratchet_active = any(rule.is_ratchet for rule in selected)

    for rule in selected:
        if not rule.supports_ledger:
            yield from rule.check(ctx)

    ledger_rules = tuple(rule for rule in registry.rules() if rule.supports_ledger)
    if ledger_rules and (ratchet_active or any(rule.id in selected_ids for rule in ledger_rules)):
        ledger = ctx.ledger
        for rule in ledger_rules:
            if rule.id not in selected_ids and (not ratchet_active or rule.id not in ledger.files):
                continue
            violations, stale = apply_rule_exemptions(ctx.repo_root, ledger, rule.id, rule.check(ctx))
            if rule.id in selected_ids:
                yield from violations
            if ratchet_active:
                yield from stale

    yield from ctx.source_failures


def _keep_for_changed(finding: Finding, changed: set[Path], registry: RuleRegistry) -> bool:
    rule = registry.get(finding.rule) if finding.rule in registry.rule_ids() else None
    scope = rule.changed_scope if rule is not None else "path"
    if scope == "global":
        return True
    if Path(finding.path) in changed:
        return True
    return scope == "path_or_dir" and any(path.is_relative_to(finding.path) for path in changed)


def evaluate_lint_gate(
    repo_root: Path | None = None,
    *,
    registry: RuleRegistry,
    packs: Iterable[str] = (),
    rules: Iterable[str] = (),
    changed_only: bool = False,
) -> dict[str, Any]:
    """Run selected registered rules and return a stable, JSON-ready gate receipt.

    Changed-only mode limits path-specific findings to edited paths. Rules whose
    ``changed_scope`` is ``"global"`` always report repository-wide findings.
    """
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    selected = registry.select(packs, rules)
    selected_ids = tuple(rule.id for rule in selected)
    if not (root / SOURCE_DIRECTORY).is_dir():
        findings = [
            Finding(_MISSING_SOURCE_RULE, SOURCE_DIRECTORY.as_posix(), 1, "Compiler source directory is missing"),
        ]
    else:
        changed = changed_paths(root)
        ctx = LintContext(
            repo_root=root,
            selected_rules=selected_ids,
            changed=changed,
            ledger_rule_ids=registry.ledger_rule_ids(),
        )
        findings = sorted(set(_run_rules(ctx, registry, selected)))
        if changed_only:
            findings = [finding for finding in findings if _keep_for_changed(finding, changed, registry)]
    return {
        "schema": LINT_SCHEMA,
        "ok": not findings,
        "summary": f"{len(findings)} lint finding(s) across {len(selected_ids)} rule(s)",
        "rules": list(selected_ids),
        "findings": [asdict(finding) for finding in findings],
    }


__all__ = ["LINT_SCHEMA", "evaluate_lint_gate"]
