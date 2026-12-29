# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate evaluation and dynamic generalization verification."""

from __future__ import annotations

from flagmega.optimize.gates.engine import (
    DECISION_SCHEMA as DECISION_SCHEMA,
)
from flagmega.optimize.gates.engine import (
    E2E_KINDS as E2E_KINDS,
)
from flagmega.optimize.gates.engine import (
    GATE_SCHEMA as GATE_SCHEMA,
)
from flagmega.optimize.gates.engine import (
    GATE_STAGES as GATE_STAGES,
)
from flagmega.optimize.gates.engine import (
    INTEGRITY_CHECKS as INTEGRITY_CHECKS,
)
from flagmega.optimize.gates.engine import (
    KERNEL_KINDS as KERNEL_KINDS,
)
from flagmega.optimize.gates.engine import (
    MIN_RUNS as MIN_RUNS,
)
from flagmega.optimize.gates.engine import (
    S1_OUTCOMES as S1_OUTCOMES,
)
from flagmega.optimize.gates.engine import (
    S2_OUTCOMES as S2_OUTCOMES,
)
from flagmega.optimize.gates.engine import (
    STATISTICS as STATISTICS,
)
from flagmega.optimize.gates.engine import (
    UNWAIVABLE_CHECKS as UNWAIVABLE_CHECKS,
)
from flagmega.optimize.gates.engine import (
    WAIVABLE_GATES as WAIVABLE_GATES,
)
from flagmega.optimize.gates.engine import (
    _file_sha256 as _file_sha256,
)
from flagmega.optimize.gates.engine import (
    accepted_kernel_ids as accepted_kernel_ids,
)
from flagmega.optimize.gates.engine import (
    active_hours as active_hours,
)
from flagmega.optimize.gates.engine import (
    artifact_for as artifact_for,
)
from flagmega.optimize.gates.engine import (
    artifact_latest as artifact_latest,
)
from flagmega.optimize.gates.engine import (
    artifact_verified as artifact_verified,
)
from flagmega.optimize.gates.engine import (
    budget_reasons as budget_reasons,
)
from flagmega.optimize.gates.engine import (
    comparison_mismatch as comparison_mismatch,
)
from flagmega.optimize.gates.engine import (
    decide as decide,
)
from flagmega.optimize.gates.engine import (
    evaluate as evaluate,
)
from flagmega.optimize.gates.engine import (
    failing_checks as failing_checks,
)
from flagmega.optimize.gates.engine import (
    failing_kernel_ids as failing_kernel_ids,
)
from flagmega.optimize.gates.engine import (
    gain_ok as gain_ok,
)
from flagmega.optimize.gates.engine import (
    hardware_ok as hardware_ok,
)
from flagmega.optimize.gates.engine import (
    kernel_row as kernel_row,
)
from flagmega.optimize.gates.engine import (
    kernel_rows as kernel_rows,
)
from flagmega.optimize.gates.engine import (
    kernel_trace_ready as kernel_trace_ready,
)
from flagmega.optimize.gates.engine import (
    kernels_ready as kernels_ready,
)
from flagmega.optimize.gates.engine import (
    kernels_waived as kernels_waived,
)
from flagmega.optimize.gates.engine import (
    loop_artifact as loop_artifact,
)
from flagmega.optimize.gates.engine import (
    missing_kernel_traces as missing_kernel_traces,
)
from flagmega.optimize.gates.engine import (
    paused_hours as paused_hours,
)
from flagmega.optimize.gates.engine import (
    pending_gain as pending_gain,
)
from flagmega.optimize.gates.engine import (
    policy_of as policy_of,
)
from flagmega.optimize.gates.engine import (
    promotable as promotable,
)
from flagmega.optimize.gates.engine import (
    ratio_of as ratio_of,
)
from flagmega.optimize.gates.engine import (
    runs_consistent as runs_consistent,
)
from flagmega.optimize.gates.engine import (
    same_value as same_value,
)
from flagmega.optimize.gates.engine import (
    stop_rule_met as stop_rule_met,
)
from flagmega.optimize.gates.engine import (
    summarize as summarize,
)
from flagmega.optimize.gates.engine import (
    target_met as target_met,
)
from flagmega.optimize.gates.engine import (
    traces_waived as traces_waived,
)
from flagmega.optimize.gates.engine import (
    valid_reference as valid_reference,
)
from flagmega.optimize.gates.engine import (
    verdict as verdict,
)
from flagmega.optimize.gates.engine import (
    waiver_for as waiver_for,
)
from flagmega.optimize.gates.engine import (
    waiver_grants as waiver_grants,
)
