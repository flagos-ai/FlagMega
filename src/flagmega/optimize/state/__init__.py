# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Event-sourced optimization run state machine."""

from __future__ import annotations

from flagmega.optimize.state.machine import (
    _IDENTIFIER as _IDENTIFIER,
)
from flagmega.optimize.state.machine import (
    _PLAN_KERNEL_KEYS as _PLAN_KERNEL_KEYS,
)
from flagmega.optimize.state.machine import (
    EVENT_SCHEMA as EVENT_SCHEMA,
)
from flagmega.optimize.state.machine import (
    JOB_STATUSES as JOB_STATUSES,
)
from flagmega.optimize.state.machine import (
    KERNEL_STATUSES as KERNEL_STATUSES,
)
from flagmega.optimize.state.machine import (
    MEASUREMENT_KINDS as MEASUREMENT_KINDS,
)
from flagmega.optimize.state.machine import (
    MEASUREMENT_STATUSES as MEASUREMENT_STATUSES,
)
from flagmega.optimize.state.machine import (
    PHASES as PHASES,
)
from flagmega.optimize.state.machine import (
    STAGES as STAGES,
)
from flagmega.optimize.state.machine import (
    STATE_SCHEMA as STATE_SCHEMA,
)
from flagmega.optimize.state.machine import (
    STOP_VERDICTS as STOP_VERDICTS,
)
from flagmega.optimize.state.machine import (
    _apply_event_locked as _apply_event_locked,
)
from flagmega.optimize.state.machine import (
    _locked as _locked,
)
from flagmega.optimize.state.machine import (
    _open_findings as _open_findings,
)
from flagmega.optimize.state.machine import (
    _plan_sota as _plan_sota,
)
from flagmega.optimize.state.machine import (
    _save_state as _save_state,
)
from flagmega.optimize.state.machine import (
    analysis_artifact_digest as analysis_artifact_digest,
)
from flagmega.optimize.state.machine import (
    analysis_current as analysis_current,
)
from flagmega.optimize.state.machine import (
    analysis_problems as analysis_problems,
)
from flagmega.optimize.state.machine import (
    analysis_ready as analysis_ready,
)
from flagmega.optimize.state.machine import (
    analysis_rulesets as analysis_rulesets,
)
from flagmega.optimize.state.machine import (
    apply_event as apply_event,
)
from flagmega.optimize.state.machine import (
    attach_timing_evidence as attach_timing_evidence,
)
from flagmega.optimize.state.machine import (
    best_artifact_digest as best_artifact_digest,
)
from flagmega.optimize.state.machine import (
    ensure_state as ensure_state,
)
from flagmega.optimize.state.machine import (
    events_path as events_path,
)
from flagmega.optimize.state.machine import (
    figures_digest as figures_digest,
)
from flagmega.optimize.state.machine import (
    figures_manifest as figures_manifest,
)
from flagmega.optimize.state.machine import (
    figures_problems as figures_problems,
)
from flagmega.optimize.state.machine import (
    freeze_contract as freeze_contract,
)
from flagmega.optimize.state.machine import (
    load_state as load_state,
)
from flagmega.optimize.state.machine import (
    lock_path as lock_path,
)
from flagmega.optimize.state.machine import (
    new_state as new_state,
)
from flagmega.optimize.state.machine import (
    normalize_measurement as normalize_measurement,
)
from flagmega.optimize.state.machine import (
    open_findings as open_findings,
)
from flagmega.optimize.state.machine import (
    read_events as read_events,
)
from flagmega.optimize.state.machine import (
    state_dir as state_dir,
)
from flagmega.optimize.state.machine import (
    state_path as state_path,
)
from flagmega.optimize.state.machine import (
    transition as transition,
)
