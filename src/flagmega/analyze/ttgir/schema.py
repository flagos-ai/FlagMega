# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Data models for pinned Triton GPU IR evidence and parsed facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from flagmega.analyze.ttgir.parser import ConvertLayoutOp

TTGIR_SCHEMA = "flagmega.ttgir-evidence/v1"


@dataclass(frozen=True)
class TtgirDump:
    """One TTGIR file discovered in a Triton dump directory."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
        }


@dataclass(frozen=True)
class TtgirEntry:
    """One pinned specialization of one program entry."""

    symbol: str
    source: str
    sha256: str
    target: str
    num_warps: int | None
    primary: bool = False

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "source": self.source,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
            "primary": self.primary,
        }


@dataclass(frozen=True)
class TtgirEvidence:
    """Every program of one artifact with at least one collected dump."""

    artifact: str
    manifest_sha256: str
    target: str
    triton_target: str | None
    entries: tuple[TtgirEntry, ...]
    dump_dir: str = field(default="", repr=False, compare=False)

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": TTGIR_SCHEMA,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "target": self.target,
            "triton_target": self.triton_target,
            "entries": [entry.to_data() for entry in self.entries],
        }


@dataclass(frozen=True)
class TtgirProgramFacts:
    """One artifact program with the layout changes its TTGIR performs."""

    symbol: str
    sha256: str
    target: str
    num_warps: int | None
    specializations: int
    convert_layouts: tuple[ConvertLayoutOp, ...]

    @property
    def convert_layout_count(self) -> int:
        return len(self.convert_layouts)

    @property
    def transitions(self) -> tuple[dict[str, Any], ...]:
        counts: dict[tuple[str, str], int] = {}
        for op in self.convert_layouts:
            key = (op.in_layout, op.out_layout)
            counts[key] = counts.get(key, 0) + 1
        return tuple(
            {"from": source, "to": target, "count": counts[source, target]}
            for source, target in sorted(counts)
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "sha256": self.sha256,
            "target": self.target,
            "num_warps": self.num_warps,
            "specializations": self.specializations,
            "convert_layout_count": self.convert_layout_count,
            "transitions": [dict(item) for item in self.transitions],
            "convert_layouts": [op.to_data() for op in self.convert_layouts],
        }


@dataclass(frozen=True)
class TtgirFacts:
    """The parsed primary dump of every program in one pinned evidence set."""

    evidence: str
    artifact: str
    manifest_sha256: str
    target: str
    triton_target: str | None
    programs: tuple[TtgirProgramFacts, ...]

    def to_data(self) -> dict[str, Any]:
        return {
            "schema": TTGIR_SCHEMA,
            "evidence": self.evidence,
            "artifact": self.artifact,
            "manifest_sha256": self.manifest_sha256,
            "target": self.target,
            "triton_target": self.triton_target,
            "programs": [program.to_data() for program in self.programs],
        }


__all__ = [
    "TTGIR_SCHEMA",
    "TtgirDump",
    "TtgirEntry",
    "TtgirEvidence",
    "TtgirFacts",
    "TtgirProgramFacts",
]
