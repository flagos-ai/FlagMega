# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Compiler selection records and provenance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from flagmega.ir.core.attributes import _freeze_mapping, _to_data


@dataclass(frozen=True)
class Candidate:
    id: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    facts: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", _freeze_mapping(self.parameters))
        object.__setattr__(self, "facts", _freeze_mapping(self.facts))

    def to_data(self) -> dict[str, object]:
        return {"id": self.id, "parameters": _to_data(self.parameters), "facts": _to_data(self.facts)}

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> Candidate:
        return cls(str(data["id"]), data.get("parameters", {}), data.get("facts", {}))


@dataclass(frozen=True)
class SelectionPoint:
    id: str
    kind: str
    candidates: tuple[Candidate, ...]
    default_candidate: str
    owner: str | None = None

    def to_data(self) -> dict[str, object]:
        return {
            "id": self.id,
            "kind": self.kind,
            "candidates": [value.to_data() for value in self.candidates],
            "default_candidate": self.default_candidate,
            "owner": self.owner,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> SelectionPoint:
        return cls(
            str(data["id"]),
            str(data["kind"]),
            tuple(Candidate.from_data(value) for value in data.get("candidates", ())),
            str(data["default_candidate"]),
            None if data.get("owner") is None else str(data["owner"]),
        )


@dataclass(frozen=True)
class SelectionRecord:
    point_id: str
    candidate_id: str
    origin: str
    policy: str
    rationale: str = ""
    evidence: tuple[str, ...] = ()

    def to_data(self) -> dict[str, object]:
        return {
            "point_id": self.point_id,
            "candidate_id": self.candidate_id,
            "origin": self.origin,
            "policy": self.policy,
            "rationale": self.rationale,
            "evidence": list(self.evidence),
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> SelectionRecord:
        return cls(
            str(data["point_id"]),
            str(data["candidate_id"]),
            str(data["origin"]),
            str(data["policy"]),
            str(data.get("rationale", "")),
            tuple(str(value) for value in data.get("evidence", ())),
        )


@dataclass(frozen=True)
class ProvenanceRecord:
    stage: str
    parent_semantic_hash: str | None
    producer: str
    rationale: str = ""

    def to_data(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "parent_semantic_hash": self.parent_semantic_hash,
            "producer": self.producer,
            "rationale": self.rationale,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> ProvenanceRecord:
        return cls(
            str(data["stage"]),
            None if data.get("parent_semantic_hash") is None else str(data["parent_semantic_hash"]),
            str(data["producer"]),
            str(data.get("rationale", "")),
        )
