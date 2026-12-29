# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Artifact subject metadata, Markdown rendering, and registry registration."""

from __future__ import annotations

from typing import Any

from flagmega.analyze.artifact.rules import KERNEL_PACK
from flagmega.analyze.artifact.schema import ArtifactFacts
from flagmega.analyze.core.model import AnalysisDocument
from flagmega.analyze.core.registry import AnalysisRegistry, SubjectDescriptor
from flagmega.analyze.core.report import render_markdown_document


def analysis_subject(facts: ArtifactFacts) -> dict[str, Any]:
    """Identify the analyzed artifact without duplicating its kernel facts."""

    return {
        "kind": "artifact",
        "artifact": facts.artifact,
        "target": facts.target,
        "entry": facts.entry,
        "semantic_hash": facts.semantic_hash,
        "manifest_sha256": facts.manifest_sha256,
        "codegen_backend": facts.codegen_backend,
        "kernels": len(facts.kernels),
        "launches": facts.launches,
    }


def render_report(document: AnalysisDocument) -> str:
    """Render a stable Markdown report of one artifact analysis document."""

    subject = document.subject
    return render_markdown_document(
        document,
        title="Artifact analysis",
        header_lines=(
            f"- artifact: `{subject.get('artifact', '')}`",
            f"- target: `{subject.get('target', '')}`",
            f"- entry: `{subject.get('entry', '')}`",
            f"- kernels: {subject.get('kernels', 0)} ({subject.get('launches', 0)} launches)",
            f"- manifest sha256: `{subject.get('manifest_sha256', '')}`",
        ),
    )


ARTIFACT_SUBJECT = SubjectDescriptor(
    kind="artifact",
    container_key="kernels",
    identity_key="entry_symbol",
    diff_metrics=("launches", "num_warps", "maxnreg"),
    render_report=render_report,
)


def register(registry: AnalysisRegistry) -> None:
    registry.register_subject(ARTIFACT_SUBJECT)
    registry.register_pack(KERNEL_PACK)


__all__ = [
    "ARTIFACT_SUBJECT",
    "analysis_subject",
    "register",
    "render_report",
]
