# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared Markdown rendering helpers for structured analysis documents."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Any

from flagmega.analyze.core.model import AnalysisDocument, Finding


def evidence_text(evidence: Any) -> str:
    return json.dumps(evidence, sort_keys=True, indent=2, ensure_ascii=False)


def render_json_evidence_body(finding: Finding) -> list[str]:
    return [
        "Evidence:",
        "",
        "```json",
        evidence_text(dict(finding.evidence)),
        "```",
        "",
    ]


def render_markdown_document(
    document: AnalysisDocument,
    *,
    title: str,
    header_lines: Sequence[str],
    render_finding_body: Callable[[Finding], Sequence[str]] = render_json_evidence_body,
) -> str:
    """Render a deterministic Markdown report with shared rules/summary/findings layout."""

    lines: list[str] = [
        f"# {title}",
        "",
        *header_lines,
        f"- document sha256: `{document.sha256}`",
        "",
        "## Rules",
        "",
    ]
    for pack in document.ruleset.get("packs", ()):
        for rule in pack.get("rules", ()):
            lines.append(f"- `{rule['name']}` ({rule['severity']}): {rule['description']}")
    summary = document.summary
    lines += [
        "",
        "## Summary",
        "",
        f"- total: {summary['total']}",
        f"- warning: {summary['by_severity']['warning']}",
        f"- error: {summary['by_severity']['error']}",
        "",
    ]
    if not document.findings:
        lines += ["No findings.", ""]
        return "\n".join(lines)
    lines += ["## Findings", ""]
    for finding in document.findings:
        location = finding.location
        symbol = location.get("entry_symbol", "")
        lines += [
            f"### `{finding.rule}` — `{symbol}`",
            "",
            f"- severity: {finding.severity}",
            f"- location: `{json.dumps(dict(location), sort_keys=True)}`",
            f"- fingerprint: `{finding.fingerprint}`",
            "",
        ]
        lines.extend(render_finding_body(finding))
        if finding.remedy:
            lines += [f"Remedy: {finding.remedy}", ""]
    return "\n".join(lines)


__all__ = [
    "evidence_text",
    "render_json_evidence_body",
    "render_markdown_document",
]
