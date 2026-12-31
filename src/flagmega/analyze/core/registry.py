# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Generic rule, pack, subject-descriptor, and registry contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from flagmega.analyze.core.model import SEVERITIES, AnalysisDocument, Finding
from flagmega.errors import UnsupportedSelectionError

RuleCheck = Callable[[Any, Any], Sequence[Finding]]
SubjectRenderer = Callable[[AnalysisDocument], str]


@dataclass(frozen=True)
class Rule:
    """One named structural check."""

    name: str
    severity: str
    description: str
    remedy: str
    check: RuleCheck

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise ValueError(f"Unknown rule severity {self.severity!r}.")
        if not self.name or "/" not in self.name:
            raise ValueError("Rule names are '<prefix>/<slug>'.")

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "severity": self.severity,
            "description": self.description,
            "remedy": self.remedy,
        }


@dataclass(frozen=True)
class RulePack:
    """A named, versioned group of rules over one kind of analysis subject."""

    name: str
    version: str
    description: str
    rules: tuple[Rule, ...]
    subject: str = "artifact"
    prefix: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("RulePack subject must be a non-empty string.")
        expected = self.prefix or self.name.split("-")[0]
        for rule in self.rules:
            if not rule.name.startswith(f"{expected}/"):
                raise ValueError(f"Rule {rule.name!r} does not belong to pack {self.name!r}.")

    def to_data(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "subject": self.subject,
            "description": self.description,
            "rules": [rule.to_data() for rule in self.rules],
        }


@dataclass(frozen=True)
class SubjectDescriptor:
    """Declarative policy for one registered analysis subject kind."""

    kind: str
    container_key: str
    identity_key: str
    diff_metrics: tuple[str, ...]
    render_report: SubjectRenderer | None = None

    def __post_init__(self) -> None:
        if not self.kind or not self.kind.strip():
            raise ValueError("SubjectDescriptor kind must be non-empty.")
        if not self.container_key or not self.identity_key:
            raise ValueError("SubjectDescriptor requires non-empty container_key and identity_key.")


class AnalysisRegistry:
    """Explicit registry mapping subject kinds to descriptors and rule packs."""

    def __init__(self) -> None:
        self._subjects: dict[str, SubjectDescriptor] = {}
        self._packs: dict[str, RulePack] = {}

    def register_subject(self, descriptor: SubjectDescriptor) -> SubjectDescriptor:
        if descriptor.kind in self._subjects:
            raise ValueError(f"Analysis subject {descriptor.kind!r} is already registered.")
        self._subjects[descriptor.kind] = descriptor
        return descriptor

    def register_pack(self, pack: RulePack) -> RulePack:
        if pack.subject not in self._subjects:
            raise ValueError(
                f"Cannot register pack {pack.name!r} for unregistered subject {pack.subject!r}."
            )
        if pack.name in self._packs:
            raise ValueError(f"Analysis pack {pack.name!r} is already registered.")
        self._packs[pack.name] = pack
        return pack

    @property
    def subject_kinds(self) -> tuple[str, ...]:
        return tuple(self._subjects)

    @property
    def subjects(self) -> Mapping[str, SubjectDescriptor]:
        return dict(self._subjects)

    def get_subject(self, kind: str) -> SubjectDescriptor:
        descriptor = self._subjects.get(kind)
        if descriptor is None:
            raise UnsupportedSelectionError(
                f"Unknown analysis subject {kind!r}; expected one of {self.subject_kinds}."
            )
        return descriptor

    def packs(self, *, subject: str | None = None) -> tuple[RulePack, ...]:
        if subject is None:
            return tuple(self._packs.values())
        self.get_subject(subject)
        return tuple(pack for pack in self._packs.values() if pack.subject == subject)


__all__ = [
    "AnalysisRegistry",
    "Rule",
    "RuleCheck",
    "RulePack",
    "SubjectDescriptor",
    "SubjectRenderer",
]
