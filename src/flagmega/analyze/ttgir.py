# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Collect and pin Triton TTGIR dumps for every program of an artifact.

``ttg.convert_layout`` is a property of the compiler's own IR, not of the
Python source an agent can read.  A dump only counts as evidence when the
tool collected it from a real Triton compilation, matched every program
entry to an artifact kernel, and pinned the bytes it will analyze.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from flagmega.analyze.ttgir_evidence import TtgirDump as TtgirDump
from flagmega.analyze.ttgir_evidence import TtgirEntry as TtgirEntry
from flagmega.analyze.ttgir_evidence import TtgirEvidence as TtgirEvidence
from flagmega.analyze.ttgir_evidence import _program_symbols as _program_symbols
from flagmega.analyze.ttgir_evidence import _require_ttgir_target
from flagmega.analyze.ttgir_evidence import collect_ttgir_dumps as collect_ttgir_dumps
from flagmega.analyze.ttgir_evidence import collect_ttgir_evidence as collect_ttgir_evidence
from flagmega.analyze.ttgir_evidence import write_ttgir_evidence as write_ttgir_evidence
from flagmega.analyze.ttgir_parser import _TARGET_RE as _TARGET_RE
from flagmega.analyze.ttgir_parser import ConvertLayoutOp as ConvertLayoutOp
from flagmega.analyze.ttgir_parser import parse_convert_layouts as parse_convert_layouts
from flagmega.analyze.ttgir_parser import supports_ttgir as supports_ttgir
from flagmega.analyze.ttgir_parser import triton_target as triton_target
from flagmega.errors import ArtifactError

TTGIR_SCHEMA = "flagmega.ttgir-evidence/v1"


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


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _nonempty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactError(f"{name} must be a non-empty string in the TTGIR evidence manifest.")
    return value


@dataclass(frozen=True)
class _PinnedEntry:
    symbol: str
    path: Path
    sha256: str
    target: str
    num_warps: int | None
    primary: bool


def _pinned_entries(root: Path, manifest: Mapping[str, Any]) -> dict[str, list[_PinnedEntry]]:
    records = manifest.get("entries")
    if not isinstance(records, list) or not records:
        raise ArtifactError(f"{root / 'manifest.json'} records no pinned TTGIR entries.")
    entries: dict[str, list[_PinnedEntry]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ArtifactError(f"TTGIR evidence entries[{index}] must be an object.")
        symbol = _nonempty(record.get("symbol"), f"entries[{index}].symbol")
        kind = record.get("kind", "ttgir")
        if kind != "ttgir":
            raise ArtifactError(f"entries[{index}].kind must be 'ttgir', not {kind!r}.")
        path_text = _nonempty(record.get("path"), f"entries[{index}].path")
        relative = Path(path_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError(
                f"entries[{index}].path {path_text!r} escapes the evidence directory; "
                "pinned dumps are relative to their manifest."
            )
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ArtifactError(
                f"entries[{index}].path {path_text!r} escapes the evidence directory {root}.")
        digest = _nonempty(record.get("sha256"), f"entries[{index}].sha256")
        if not _SHA256_RE.match(digest):
            raise ArtifactError(f"entries[{index}].sha256 must be a sha256 hex digest.")
        target = _nonempty(record.get("target"), f"entries[{index}].target")
        warps = record.get("num_warps")
        if warps is not None and (type(warps) is not int or warps < 1):
            raise ArtifactError(f"entries[{index}].num_warps must be a positive integer or null.")
        primary = record.get("primary")
        if not isinstance(primary, bool):
            raise ArtifactError(f"entries[{index}].primary must be a boolean.")
        entries.setdefault(symbol, []).append(
            _PinnedEntry(symbol=symbol, path=path, sha256=digest, target=target,
                         num_warps=warps, primary=primary))
    return entries


def collect_ttgir_facts(evidence_dir: str | Path) -> TtgirFacts:
    """Parse the pinned primary dump of every program, verifying its bytes."""

    root = Path(evidence_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ArtifactError(
            f"{manifest_path}: pinned TTGIR evidence is missing; collect it with "
            "`flagmega analyze ttgir --artifact ... --dump-dir ... --output ...`.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ArtifactError(f"{manifest_path}: cannot read the TTGIR evidence manifest: {error}.") from error
    if not isinstance(manifest, Mapping):
        raise ArtifactError(f"{manifest_path}: the TTGIR evidence manifest must be an object.")
    if manifest.get("schema") != TTGIR_SCHEMA:
        raise ArtifactError(
            f"{manifest_path}: schema must be {TTGIR_SCHEMA!r}, not {manifest.get('schema')!r}.")
    artifact = _nonempty(manifest.get("artifact"), "artifact")
    if not Path(artifact).is_absolute():
        raise ArtifactError("artifact must be an absolute path in the TTGIR evidence manifest.")
    manifest_sha = _nonempty(manifest.get("manifest_sha256"), "manifest_sha256")
    if not _SHA256_RE.match(manifest_sha):
        raise ArtifactError("manifest_sha256 must be a sha256 hex digest.")
    target = _nonempty(manifest.get("target"), "target")
    _require_ttgir_target(target)
    triton = manifest.get("triton_target")
    if triton is not None:
        triton = _nonempty(triton, "triton_target")

    entries = _pinned_entries(root, manifest)
    programs: list[TtgirProgramFacts] = []
    for symbol in sorted(entries):
        pinned = entries[symbol]
        primaries = [entry for entry in pinned if entry.primary]
        if len(primaries) != 1:
            raise ArtifactError(
                f"TTGIR evidence must mark exactly one primary dump for program {symbol!r}; "
                f"found {len(primaries)}.")
        primary = primaries[0]
        try:
            raw = primary.path.read_bytes()
        except OSError as error:
            raise ArtifactError(f"Cannot read pinned TTGIR dump {primary.path}: {error}.") from error
        if sha256(raw).hexdigest() != primary.sha256:
            raise ArtifactError(
                f"{primary.path}: TTGIR dump changed after collection (sha256 mismatch).")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactError(f"{primary.path}: TTGIR dump is not UTF-8: {error}.") from error
        header = _TARGET_RE.search(text)
        if header is None:
            raise ArtifactError(f"{primary.path}: not a Triton TTGIR dump (no ttg.target).")
        if header.group(1) != primary.target:
            raise ArtifactError(
                f"{primary.path}: dump target {header.group(1)!r} does not match the pinned "
                f"record {primary.target!r}.")
        programs.append(
            TtgirProgramFacts(
                symbol=symbol,
                sha256=primary.sha256,
                target=primary.target,
                num_warps=primary.num_warps,
                specializations=len(pinned),
                convert_layouts=parse_convert_layouts(text),
            )
        )
    return TtgirFacts(
        evidence=str(root),
        artifact=artifact,
        manifest_sha256=manifest_sha,
        target=target,
        triton_target=triton,
        programs=tuple(programs),
    )


def require_matching_artifact(facts: TtgirFacts, artifact_facts: Any) -> None:
    """Bind pinned evidence to the build's manifest digest."""

    if facts.manifest_sha256 != artifact_facts.manifest_sha256:
        raise ArtifactError(
            "The pinned TTGIR evidence was collected from a different build of the artifact "
            "(artifact.json changed); re-capture it before analyzing.")


__all__ = [
    "TTGIR_SCHEMA",
    "ConvertLayoutOp",
    "TtgirDump",
    "TtgirEntry",
    "TtgirEvidence",
    "TtgirFacts",
    "TtgirProgramFacts",
    "collect_ttgir_dumps",
    "collect_ttgir_evidence",
    "collect_ttgir_facts",
    "parse_convert_layouts",
    "require_matching_artifact",
    "supports_ttgir",
    "triton_target",
    "write_ttgir_evidence",
]
