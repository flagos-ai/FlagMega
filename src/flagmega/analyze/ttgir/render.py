# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""TTGIR subject metadata, Markdown rendering, and registry registration."""

from __future__ import annotations

from typing import Any

from flagmega.analyze.core.model import AnalysisDocument, Finding
from flagmega.analyze.core.registry import AnalysisRegistry, SubjectDescriptor
from flagmega.analyze.core.report import render_markdown_document
from flagmega.analyze.ttgir.rules import TTGIR_PACK
from flagmega.analyze.ttgir.schema import TtgirFacts


def ttgir_subject(facts: TtgirFacts) -> dict[str, Any]:
    """Identify one pinned TTGIR evidence set without duplicating its programs."""

    return {
        "kind": "ttgir",
        "evidence": facts.evidence,
        "artifact": facts.artifact,
        "target": facts.target,
        "triton_target": facts.triton_target,
        "manifest_sha256": facts.manifest_sha256,
        "programs": len(facts.programs),
    }


def _render_ttgir_finding_body(finding: Finding) -> list[str]:
    transitions = finding.evidence.get("transitions", ())
    if not transitions:
        return []
    lines = ["Transitions:", ""]
    for item in transitions:
        lines.append(f"- `{item['from']}` -> `{item['to']}` x{item['count']}")
    lines.append("")
    return lines


def render_ttgir_report(document: AnalysisDocument) -> str:
    """Render a stable Markdown report of one TTGIR analysis document."""

    subject = document.subject
    target = subject.get("target", "")
    triton = subject.get("triton_target")
    return render_markdown_document(
        document,
        title="TTGIR analysis",
        header_lines=(
            f"- artifact: `{subject.get('artifact', '')}`",
            f"- evidence: `{subject.get('evidence', '')}`",
            f"- target: `{target}`" + (f" (Triton `{triton}`)" if triton else ""),
            f"- programs: {subject.get('programs', 0)}",
            f"- manifest sha256: `{subject.get('manifest_sha256', '')}`",
        ),
        render_finding_body=_render_ttgir_finding_body,
    )


TTGIR_SUBJECT = SubjectDescriptor(
    kind="ttgir",
    container_key="programs",
    identity_key="symbol",
    diff_metrics=("convert_layout_count", "num_warps"),
    render_report=render_ttgir_report,
)


def register(registry: AnalysisRegistry) -> None:
    registry.register_subject(TTGIR_SUBJECT)
    registry.register_pack(TTGIR_PACK)


__all__ = [
    "TTGIR_SUBJECT",
    "register",
    "render_ttgir_report",
    "ttgir_subject",
]
