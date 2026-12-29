# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic structural analysis of executable artifacts.

Each kernel of the artifact's launch graph is one operator.  Analysis turns
that structure into findings with stable fingerprints, so an optimization run
can record what was found, waive what it accepts, and later prove the finding
disappeared by re-running the same ruleset.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.analyze.artifact import (
    ARTIFACT_SUBJECT,
    KERNEL_PACK,
    ArtifactFacts,
    CallFact,
    KernelFact,
    analysis_subject,
    collect_artifact_facts,
    render_report,
)
from flagmega.analyze.artifact import register as _register_artifact
from flagmega.analyze.core import (
    ANALYSIS_DIFF_SCHEMA,
    ANALYSIS_SCHEMA,
    RULESET_SCHEMA,
    SEVERITIES,
    AnalysisDocument,
    AnalysisRegistry,
    Finding,
    Rule,
    RulePack,
    SubjectDescriptor,
    build_ruleset,
    canonical_json,
    finding_fingerprint,
    render_diff_report,
    run_subject_analysis,
)
from flagmega.analyze.core import diff_analysis_documents as _diff_analysis_documents
from flagmega.analyze.core import select_packs as _select_packs
from flagmega.analyze.cubin import (
    CUBIN_PACK,
    CUBIN_SCHEMA,
    CUBIN_SUBJECT,
    CubinFacts,
    CubinProgramFacts,
    collect_cubin_facts,
    cubin_subject,
    load_cubin_evidence,
    render_cubin_report,
    write_cubin_evidence,
)
from flagmega.analyze.cubin import register as _register_cubin
from flagmega.analyze.trace import (
    TRACE_SCHEMA,
    KernelLaunchRecord,
    TraceDocument,
    TraceFault,
    render_trace_report,
    run_trace_analysis,
)
from flagmega.analyze.ttgir import (
    TTGIR_PACK,
    TTGIR_SCHEMA,
    TTGIR_SUBJECT,
    ConvertLayoutOp,
    TtgirFacts,
    TtgirProgramFacts,
    collect_ttgir_facts,
    parse_convert_layouts,
    render_ttgir_report,
    require_matching_artifact,
    reuse_cached_ttgir,
    ttgir_subject,
)
from flagmega.analyze.ttgir import register as _register_ttgir


def _build_default_registry() -> AnalysisRegistry:
    registry = AnalysisRegistry()
    _register_artifact(registry)
    _register_ttgir(registry)
    _register_cubin(registry)
    return registry


DEFAULT_REGISTRY = _build_default_registry()
SUBJECT_KINDS = DEFAULT_REGISTRY.subject_kinds


def registered_packs(
    *,
    subject: str | None = None,
    registry: AnalysisRegistry | None = None,
) -> tuple[RulePack, ...]:
    """Return registered packs in registration order."""

    return (registry or DEFAULT_REGISTRY).packs(subject=subject)


def select_packs(
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    subject: str = "artifact",
    registry: AnalysisRegistry | None = None,
) -> tuple[RulePack, ...]:
    """Resolve requested pack/rule names for one registered subject kind."""

    return _select_packs(
        registry or DEFAULT_REGISTRY,
        packs=packs,
        rules=rules,
        subject=subject,
    )


def run_analysis(
    facts: ArtifactFacts,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    registry: AnalysisRegistry | None = None,
) -> AnalysisDocument:
    """Run every selected artifact rule over every kernel and return the document."""

    return run_subject_analysis(
        registry or DEFAULT_REGISTRY,
        subject_kind="artifact",
        facts=facts,
        programs=facts.kernels,
        subject=analysis_subject(facts),
        packs=packs,
        rules=rules,
    )


def run_ttgir_analysis(
    facts: TtgirFacts,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    registry: AnalysisRegistry | None = None,
) -> AnalysisDocument:
    """Run every selected TTGIR rule over every pinned program."""

    return run_subject_analysis(
        registry or DEFAULT_REGISTRY,
        subject_kind="ttgir",
        facts=facts,
        programs=facts.programs,
        subject=ttgir_subject(facts),
        packs=packs,
        rules=rules,
    )


def analyze_ttgir_evidence(
    artifact_facts: ArtifactFacts,
    evidence_dir: str | Path,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    registry: AnalysisRegistry | None = None,
) -> AnalysisDocument:
    """Verify pinned TTGIR evidence against ``artifact_facts`` and run selected rules."""

    ttgir_facts = collect_ttgir_facts(evidence_dir)
    require_matching_artifact(ttgir_facts, artifact_facts)
    return run_ttgir_analysis(ttgir_facts, packs=packs, rules=rules, registry=registry)


def run_cubin_analysis(
    facts: CubinFacts,
    *,
    packs: Sequence[str] = (),
    rules: Sequence[str] = (),
    registry: AnalysisRegistry | None = None,
) -> AnalysisDocument:
    """Run every selected static microarchitecture rule over the cache facts."""

    return run_subject_analysis(
        registry or DEFAULT_REGISTRY,
        subject_kind="cubin",
        facts=facts,
        programs=facts.programs,
        subject=cubin_subject(facts),
        packs=packs,
        rules=rules,
    )


def diff_analysis_documents(
    lhs: Mapping[str, Any],
    rhs: Mapping[str, Any],
    *,
    registry: AnalysisRegistry | None = None,
) -> dict[str, Any]:
    """Compare two analysis documents for the same registered subject kind."""

    return _diff_analysis_documents(lhs, rhs, registry=registry or DEFAULT_REGISTRY)


__all__ = [
    "ANALYSIS_DIFF_SCHEMA",
    "ANALYSIS_SCHEMA",
    "ARTIFACT_SUBJECT",
    "CUBIN_PACK",
    "CUBIN_SCHEMA",
    "CUBIN_SUBJECT",
    "DEFAULT_REGISTRY",
    "KERNEL_PACK",
    "RULESET_SCHEMA",
    "SEVERITIES",
    "SUBJECT_KINDS",
    "TRACE_SCHEMA",
    "TTGIR_PACK",
    "TTGIR_SCHEMA",
    "TTGIR_SUBJECT",
    "AnalysisDocument",
    "AnalysisRegistry",
    "ArtifactFacts",
    "CallFact",
    "ConvertLayoutOp",
    "CubinFacts",
    "CubinProgramFacts",
    "Finding",
    "KernelFact",
    "KernelLaunchRecord",
    "Rule",
    "RulePack",
    "SubjectDescriptor",
    "TraceDocument",
    "TraceFault",
    "TtgirFacts",
    "TtgirProgramFacts",
    "analysis_subject",
    "analyze_ttgir_evidence",
    "build_ruleset",
    "canonical_json",
    "collect_artifact_facts",
    "collect_cubin_facts",
    "collect_ttgir_facts",
    "cubin_subject",
    "diff_analysis_documents",
    "finding_fingerprint",
    "load_cubin_evidence",
    "parse_convert_layouts",
    "registered_packs",
    "render_cubin_report",
    "render_diff_report",
    "render_report",
    "render_trace_report",
    "render_ttgir_report",
    "require_matching_artifact",
    "reuse_cached_ttgir",
    "run_analysis",
    "run_cubin_analysis",
    "run_subject_analysis",
    "run_trace_analysis",
    "run_ttgir_analysis",
    "select_packs",
    "ttgir_subject",
    "write_cubin_evidence",
]
