# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Telemetry slice: operator profiling, kernel traces, and stage IR evidence."""

from __future__ import annotations

from flagmega.optimize.telemetry import profile, stage_ir, trace

__all__ = ["profile", "stage_ir", "trace"]
