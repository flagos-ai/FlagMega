# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Core optimization primitives: errors, clock, workspace paths, metrics, and device leases."""

from __future__ import annotations

from flagmega.optimize.core.clock import hours_between, parse_time, utcnow
from flagmega.optimize.core.errors import (
    ArtifactCheckError,
    DecisionRequired,
    EvidenceMissing,
    FigureError,
    JobError,
    OptimizeError,
    ResourceError,
    StateError,
    TaskError,
    exit_code,
)

__all__ = [
    "ArtifactCheckError",
    "DecisionRequired",
    "EvidenceMissing",
    "FigureError",
    "JobError",
    "OptimizeError",
    "ResourceError",
    "StateError",
    "TaskError",
    "exit_code",
    "hours_between",
    "parse_time",
    "utcnow",
]
