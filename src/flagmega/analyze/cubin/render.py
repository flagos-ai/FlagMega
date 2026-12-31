# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cubin subject metadata, Markdown rendering, and registry registration."""

from __future__ import annotations

from typing import Any

from flagmega.analyze.core.model import AnalysisDocument
from flagmega.analyze.core.registry import AnalysisRegistry, SubjectDescriptor
from flagmega.analyze.cubin.collector import CubinFacts
from flagmega.analyze.cubin.rules import CUBIN_PACK


def cubin_subject(facts: CubinFacts) -> dict[str, Any]:
    """Identify one cubin cache scan without duplicating its program records."""

    return {
        "kind": "cubin",
        "cache_dir": facts.cache_dir,
        "target": facts.target,
        "artifact": facts.artifact,
        "manifest_sha256": facts.manifest_sha256,
        "programs": len(facts.programs),
    }


def render_cubin_report(document: AnalysisDocument) -> str:
    """Render program resources, instruction counts and structural findings."""

    lines = [
        "# Cubin analysis",
        "",
        f"- cache: `{document.subject['cache_dir']}`",
        f"- target: `{document.subject.get('target') or 'mixed or unknown'}`",
        f"- findings: {document.summary['total']}",
        "",
        "| Symbol | Regs | Stack / local R/W | Smem | Warps | Waves | LDG128 / TMA | PDL wait / release |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in document.facts["programs"]:
        lines.append(
            f"| `{p['symbol']}` | {p['registers']} | "
            f"{p['stack_frame_bytes']} B / {p['local_loads']}/{p['local_stores']} | "
            f"{p['shared_memory_bytes']} B | {p['num_warps']} | {p['theoretical_occupancy_waves']} | "
            f"{p['ld_global_128']}/{p['tma_bulk_loads']} | {p['pdl_wait_count']}/{p['pdl_launch_dependents_count']} |"
        )
    if document.findings:
        lines.extend(["", "## Findings", ""])
        lines.extend(
            f"- `{f.rule}` ({f.severity}) `{f.location['entry_symbol']}` — {f.remedy}"
            for f in document.findings
        )
    return "\n".join(lines) + "\n"


CUBIN_SUBJECT = SubjectDescriptor(
    kind="cubin",
    container_key="programs",
    identity_key="symbol",
    diff_metrics=(
        "registers",
        "stack_frame_bytes",
        "local_loads",
        "local_stores",
        "shared_memory_bytes",
        "theoretical_occupancy_waves",
        "ld_global_128",
        "tma_bulk_loads",
        "pdl_wait_count",
        "pdl_launch_dependents_count",
        "bar_sync_count",
        "instruction_count",
    ),
    render_report=render_cubin_report,
)


def register(registry: AnalysisRegistry) -> None:
    registry.register_subject(CUBIN_SUBJECT)
    registry.register_pack(CUBIN_PACK)


__all__ = [
    "CUBIN_SUBJECT",
    "cubin_subject",
    "register",
    "render_cubin_report",
]
