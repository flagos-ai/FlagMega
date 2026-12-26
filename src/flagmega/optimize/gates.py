# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic gates and decisions for the optimization workflow.

The orchestrator never decides whether a stage passed.  This module reads the
recorded state and returns a check list, a pass flag, and -- at ``DECIDE`` --
one of the documented outcomes.  Every check carries the numbers it used, so a
report can quote the gate instead of paraphrasing it.  Nothing here reads the
wall clock unless the caller omits ``now``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flagmega.optimize import clock
from flagmega.optimize.errors import StateError
from flagmega.optimize.gate_checks.closure import _apply_waiver, _done_checks
from flagmega.optimize.gate_checks.closure import _file_sha256 as _file_sha256
from flagmega.optimize.gate_checks.metrics import DECISION_SCHEMA as DECISION_SCHEMA
from flagmega.optimize.gate_checks.metrics import E2E_KINDS as E2E_KINDS
from flagmega.optimize.gate_checks.metrics import GATE_SCHEMA as GATE_SCHEMA
from flagmega.optimize.gate_checks.metrics import GATE_STAGES as GATE_STAGES
from flagmega.optimize.gate_checks.metrics import INTEGRITY_CHECKS as INTEGRITY_CHECKS
from flagmega.optimize.gate_checks.metrics import KERNEL_KINDS as KERNEL_KINDS
from flagmega.optimize.gate_checks.metrics import MIN_RUNS as MIN_RUNS
from flagmega.optimize.gate_checks.metrics import S1_OUTCOMES as S1_OUTCOMES
from flagmega.optimize.gate_checks.metrics import S2_OUTCOMES as S2_OUTCOMES
from flagmega.optimize.gate_checks.metrics import STATISTICS as STATISTICS
from flagmega.optimize.gate_checks.metrics import UNWAIVABLE_CHECKS as UNWAIVABLE_CHECKS
from flagmega.optimize.gate_checks.metrics import WAIVABLE_GATES as WAIVABLE_GATES
from flagmega.optimize.gate_checks.metrics import comparison_mismatch as comparison_mismatch
from flagmega.optimize.gate_checks.metrics import gain_ok as gain_ok
from flagmega.optimize.gate_checks.metrics import hardware_ok as hardware_ok
from flagmega.optimize.gate_checks.metrics import policy_of as policy_of
from flagmega.optimize.gate_checks.metrics import promotable as promotable
from flagmega.optimize.gate_checks.metrics import ratio_of as ratio_of
from flagmega.optimize.gate_checks.metrics import runs_consistent as runs_consistent
from flagmega.optimize.gate_checks.metrics import same_value as same_value
from flagmega.optimize.gate_checks.metrics import summarize as summarize
from flagmega.optimize.gate_checks.metrics import valid_reference as valid_reference
from flagmega.optimize.gate_checks.progress import accepted_kernel_ids as accepted_kernel_ids
from flagmega.optimize.gate_checks.progress import active_hours as active_hours
from flagmega.optimize.gate_checks.progress import artifact_for as artifact_for
from flagmega.optimize.gate_checks.progress import artifact_latest as artifact_latest
from flagmega.optimize.gate_checks.progress import artifact_verified as artifact_verified
from flagmega.optimize.gate_checks.progress import budget_reasons as budget_reasons
from flagmega.optimize.gate_checks.progress import failing_kernel_ids as failing_kernel_ids
from flagmega.optimize.gate_checks.progress import kernel_row as kernel_row
from flagmega.optimize.gate_checks.progress import kernel_rows as kernel_rows
from flagmega.optimize.gate_checks.progress import kernel_trace_ready as kernel_trace_ready
from flagmega.optimize.gate_checks.progress import kernels_ready as kernels_ready
from flagmega.optimize.gate_checks.progress import kernels_waived as kernels_waived
from flagmega.optimize.gate_checks.progress import loop_artifact as loop_artifact
from flagmega.optimize.gate_checks.progress import missing_kernel_traces as missing_kernel_traces
from flagmega.optimize.gate_checks.progress import paused_hours as paused_hours
from flagmega.optimize.gate_checks.progress import pending_gain as pending_gain
from flagmega.optimize.gate_checks.progress import stop_rule_met as stop_rule_met
from flagmega.optimize.gate_checks.progress import target_met as target_met
from flagmega.optimize.gate_checks.progress import traces_waived as traces_waived
from flagmega.optimize.gate_checks.progress import waiver_for as waiver_for
from flagmega.optimize.gate_checks.progress import waiver_grants as waiver_grants
from flagmega.optimize.gate_checks.stages import _fmt, _s0_checks, _s1_checks, _s2_checks


def verdict(state: Mapping[str, Any]) -> str | None:
    """What a finished run may claim: ``target_met``, ``no_gain``, ``budget``, or ``stopped``."""

    if state.get("phase") != "DONE":
        return None
    return "stopped" if state.get("stop_kind") == "manual" else state.get("stop_kind")


def evaluate(state: Mapping[str, Any], stage: str, now: str | None = None) -> dict[str, Any]:
    """Evaluate one gate against the recorded state, without mutating it."""

    stage = str(stage).lower()
    if stage not in GATE_STAGES:
        raise StateError(f"unknown gate stage {stage!r}; expected one of {', '.join(GATE_STAGES)}")
    at = now or clock.utcnow()
    policy = policy_of(state)
    checks: list[dict[str, Any]] = []

    if stage == "s0":
        _s0_checks(state, policy, checks)
    elif stage == "s1":
        _s1_checks(state, policy, checks)
    elif stage == "s2":
        _s2_checks(state, policy, checks, at)
    else:
        _done_checks(state, checks)

    waived = _apply_waiver(state, stage, checks) if stage in WAIVABLE_GATES else False
    if stage == "s2":
        completion = next(entry for entry in checks if entry["id"] == "completion")
        completion["informational"] = False
    passed = all(entry["ok"] for entry in checks if not entry.get("informational"))
    failing = [entry for entry in checks if not entry["ok"] and not entry.get("informational")]
    if passed and waived:
        summary = f"{stage} pass (waived)"
    elif passed:
        summary = f"{stage} pass"
    else:
        summary = f"{stage} fail: " + "; ".join(f"{entry['id']}: {entry['detail']}" for entry in failing)

    return {
        "schema": GATE_SCHEMA,
        "stage": stage,
        "at": at,
        "revision": state.get("revision"),
        "pass": passed,
        "waived": waived,
        "checks": checks,
        "summary": summary,
    }


def failing_checks(state: Mapping[str, Any], stage: str, now: str | None = None) -> list[str]:
    """Ids of the non-informational checks that fail before any waiver applies.

    The list includes :data:`UNWAIVABLE_CHECKS`; the state machine refuses to
    waive those by name.
    """

    unwaived = dict(state)
    unwaived["waivers"] = {}
    gate = evaluate(unwaived, stage, now)
    return [entry["id"] for entry in gate["checks"] if not entry["ok"] and not entry.get("informational")]


def _counters(state: Mapping[str, Any], now: str) -> dict[str, Any]:
    budget = state.get("budget") or {}
    return {
        "stage1_hours": round(active_hours(state, now, "S1"), 3),
        "stage2_hours": round(active_hours(state, now, "S2"), 3),
        "total_hours": round(active_hours(state, now), 3),
        "paused_hours": round(paused_hours(state, now), 3),
        "big_loops": int(budget.get("big_loops", 0) or 0),
        "s1_loops": int(budget.get("s1_loops", 0) or 0),
        "s2_loops": int(budget.get("s2_loops", 0) or 0),
        "no_gain_rounds": int(budget.get("no_gain_rounds", 0) or 0),
    }


def decide(state: Mapping[str, Any], now: str | None = None) -> dict[str, Any]:
    """Return the only legal outcome for a loop that reached ``DECIDE``."""

    at = now or clock.utcnow()
    phase = state.get("phase")
    if phase not in ("S1", "S2"):
        raise StateError(f"decide needs an active S1 or S2 phase, state is {phase!r}")
    if state.get("stage") != "DECIDE":
        raise StateError("decide requires the loop to reach the DECIDE stage")

    policy = policy_of(state)
    measurements = state.get("measurements") or {}
    best = measurements.get("best")
    unit = policy["unit"]

    counters = _counters(state, at)
    pending = pending_gain(state)
    if pending is not None:
        counters["no_gain_rounds"] = pending[0]
        counters["gained"] = pending[1]

    if phase == "S1":
        gate = evaluate(state, "s1", at)
        outcome = "s1_pass" if gate["pass"] else "s1_blocked"
        rationale = gate["summary"] if gate["pass"] else (
            "S1 gate failed; ask the user before continuing: " + gate["summary"]
        )
        return {
            "schema": DECISION_SCHEMA,
            "phase": phase,
            "at": at,
            "outcome": outcome,
            "rationale": rationale,
            "gate": gate,
            "counters": counters,
        }

    gate = evaluate(state, "s2", at)
    target_ok = target_met(state)
    integrity = [
        entry for entry in gate["checks"] if entry["id"] in INTEGRITY_CHECKS and not entry["ok"]
    ]
    no_gain = int(counters["no_gain_rounds"])
    stalled = no_gain >= policy["no_gain_rounds"]
    reasons = budget_reasons(state, at)
    incomplete = "; ".join(f"{entry['id']}: {entry['detail']}" for entry in integrity)

    if target_ok and not integrity:
        outcome = "s2_done"
        rationale = (
            f"target reached: best {_fmt((best or {}).get('value'), unit)} vs "
            f"target {_fmt(policy.get('target'), unit)}"
        )
    elif target_ok and not (stalled or reasons):
        outcome = "continue"
        rationale = "target reached but verification is incomplete: " + incomplete
    elif stalled:
        outcome = "s2_stalled"
        rationale = (
            f"{no_gain} consecutive loop(s) without a gain above "
            f"{policy['noise_pct']:.1f}%; best {_fmt((best or {}).get('value'), unit)}"
        )
        if integrity:
            rationale += "; verification incomplete: " + incomplete
    elif reasons:
        outcome = "s2_budget"
        rationale = "stop condition reached: " + "; ".join(reasons)
        if integrity:
            rationale += "; verification incomplete: " + incomplete
    else:
        outcome = "continue"
        rationale = "S2 gate not met and no stop condition fired: " + gate["summary"]

    return {
        "schema": DECISION_SCHEMA,
        "phase": phase,
        "at": at,
        "outcome": outcome,
        "rationale": rationale,
        "gate": gate,
        "counters": counters,
    }
