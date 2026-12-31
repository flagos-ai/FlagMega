# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic rule selection, ruleset serialization, and document assembly."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from flagmega.analyze.core.model import (
    AnalysisDocument,
    Finding,
    jsonable,
    ordered_findings,
)
from flagmega.analyze.core.registry import AnalysisRegistry, RulePack
from flagmega.errors import UnsupportedSelectionError

RULESET_SCHEMA = "flagmega.analysis-ruleset/v1"


def select_packs(
    registry: AnalysisRegistry,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    subject: str = "artifact",
) -> tuple[RulePack, ...]:
    """Resolve requested pack/rule names for one registered subject kind."""

    registry.get_subject(subject)
    available = registry.packs()
    by_pack = {pack.name: pack for pack in available}
    requested_packs = tuple(dict.fromkeys(packs))
    unknown_packs = [name for name in requested_packs if name not in by_pack]
    if unknown_packs:
        raise UnsupportedSelectionError(
            f"Unknown analysis pack {unknown_packs[0]!r}; registered packs: "
            + ", ".join(pack.name for pack in available)
        )
    wrong_subject = [
        name for name in requested_packs if by_pack[name].subject != subject
    ]
    if wrong_subject:
        raise UnsupportedSelectionError(
            f"Analysis pack {wrong_subject[0]!r} analyzes {by_pack[wrong_subject[0]].subject!r} "
            f"subjects, not {subject!r}."
        )

    selected = [
        pack for pack in available
        if pack.subject == subject and (not requested_packs or pack.name in requested_packs)
    ]

    requested_rules = tuple(dict.fromkeys(rules))
    if requested_rules:
        known = {rule.name: rule for pack in selected for rule in pack.rules}
        unknown_rules = [name for name in requested_rules if name not in known]
        if unknown_rules:
            raise UnsupportedSelectionError(
                f"Unknown analysis rule {unknown_rules[0]!r}; registered rules: "
                + ", ".join(sorted(rule.name for pack in available for rule in pack.rules))
            )
        wanted = set(requested_rules)
        selected = [
            RulePack(
                name=pack.name,
                version=pack.version,
                description=pack.description,
                rules=tuple(rule for rule in pack.rules if rule.name in wanted),
                subject=pack.subject,
                prefix=pack.prefix,
            )
            for pack in selected
        ]
        selected = [pack for pack in selected if pack.rules]

    if not selected:
        raise UnsupportedSelectionError("Analysis selection matches no registered rule.")
    return tuple(selected)


def build_ruleset(packs: Sequence[RulePack]) -> dict[str, Any]:
    return {
        "schema": RULESET_SCHEMA,
        "packs": [pack.to_data() for pack in packs],
    }


def run_rules(
    facts: Any,
    programs: Sequence[Any],
    subject: Mapping[str, Any],
    selected: Sequence[RulePack],
) -> AnalysisDocument:
    """Execute ``selected`` rule packs over ``programs`` and build one document."""

    findings: list[Finding] = []
    for pack in selected:
        for rule in pack.rules:
            for program in programs:
                produced = rule.check(facts, program)
                for finding in produced:
                    if finding.rule != rule.name:
                        raise ValueError(
                            f"Rule {rule.name!r} produced a finding for {finding.rule!r}."
                        )
                    findings.append(finding)
    return AnalysisDocument(
        subject=subject,
        ruleset=build_ruleset(selected),
        facts=jsonable(facts.to_data()),
        findings=ordered_findings(findings),
    )


def run_subject_analysis(
    registry: AnalysisRegistry,
    *,
    subject_kind: str,
    facts: Any,
    programs: Sequence[Any],
    subject: Mapping[str, Any],
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
) -> AnalysisDocument:
    """Select packs for ``subject_kind`` and run them over ``programs``."""

    selected = select_packs(registry, packs=packs, rules=rules, subject=subject_kind)
    return run_rules(facts, programs, subject, selected)


def finding_data(finding: Finding) -> Mapping[str, Any]:
    return finding.to_data()


__all__ = [
    "RULESET_SCHEMA",
    "build_ruleset",
    "finding_data",
    "run_rules",
    "run_subject_analysis",
    "select_packs",
]
