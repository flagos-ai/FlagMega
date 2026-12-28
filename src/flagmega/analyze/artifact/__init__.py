# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Executable artifact launch-graph analysis slice."""

from flagmega.analyze.artifact.collector import collect_artifact_facts
from flagmega.analyze.artifact.render import (
    ARTIFACT_SUBJECT,
    analysis_subject,
    register,
    render_report,
)
from flagmega.analyze.artifact.rules import KERNEL_PACK
from flagmega.analyze.artifact.schema import (
    PROGRAM_EXECUTION,
    PROGRAM_INVOCATIONS,
    ArtifactFacts,
    CallFact,
    KernelFact,
    index_manifest_kernels,
    literal_assignment,
    manifest_analysis_scope,
)

__all__ = [
    "ARTIFACT_SUBJECT",
    "KERNEL_PACK",
    "PROGRAM_EXECUTION",
    "PROGRAM_INVOCATIONS",
    "ArtifactFacts",
    "CallFact",
    "KernelFact",
    "analysis_subject",
    "collect_artifact_facts",
    "index_manifest_kernels",
    "literal_assignment",
    "manifest_analysis_scope",
    "register",
    "render_report",
]
