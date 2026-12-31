# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Subject-agnostic analysis core: data model, registry, execution engine, diff, and report helpers."""

from flagmega.analyze.core.diff import (
    ANALYSIS_DIFF_SCHEMA,
    diff_analysis_documents,
    render_diff_report,
)
from flagmega.analyze.core.engine import (
    RULESET_SCHEMA,
    build_ruleset,
    finding_data,
    run_rules,
    run_subject_analysis,
    select_packs,
)
from flagmega.analyze.core.model import (
    ANALYSIS_SCHEMA,
    SEVERITIES,
    AnalysisDocument,
    Finding,
    canonical_json,
    digest,
    finding_fingerprint,
    jsonable,
    ordered_findings,
)
from flagmega.analyze.core.registry import (
    AnalysisRegistry,
    Rule,
    RuleCheck,
    RulePack,
    SubjectDescriptor,
    SubjectRenderer,
)
from flagmega.analyze.core.report import (
    evidence_text,
    render_json_evidence_body,
    render_markdown_document,
)

__all__ = [
    "ANALYSIS_DIFF_SCHEMA",
    "ANALYSIS_SCHEMA",
    "RULESET_SCHEMA",
    "SEVERITIES",
    "AnalysisDocument",
    "AnalysisRegistry",
    "Finding",
    "Rule",
    "RuleCheck",
    "RulePack",
    "SubjectDescriptor",
    "SubjectRenderer",
    "build_ruleset",
    "canonical_json",
    "diff_analysis_documents",
    "digest",
    "evidence_text",
    "finding_data",
    "finding_fingerprint",
    "jsonable",
    "ordered_findings",
    "render_diff_report",
    "render_json_evidence_body",
    "render_markdown_document",
    "run_rules",
    "run_subject_analysis",
    "select_packs",
]
