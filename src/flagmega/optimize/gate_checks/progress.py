# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Track loop readiness, timing budgets, and accepted results."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flagmega.optimize import clock
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize.errors import StateError
from flagmega.optimize.gate_checks.metrics import (
    _finite,
    comparison_mismatch,
    gain_ok,
    hardware_ok,
    policy_of,
    promotable,
    ratio_of,
    valid_reference,
)
from flagmega.optimize.gate_checks.stages import _fmt, _pct


def kernel_row(
    state: Mapping[str, Any],
    kernel_id: str,
    record: Mapping[str, Any],
    stage: str | None = None,
) -> dict[str, Any]:
    """The gate's view of one planned kernel.

    The rules follow the gate being evaluated, not the run's current phase: a
    finished run re-evaluated as ``s2`` must reach the same verdict it did at
    DECIDE, and a finished run re-evaluated as ``s1`` must still exempt a
    kernel with no SOTA implementation.
    """

    policy = policy_of(state)
    if stage is None:
        phase = state.get("phase")
        if phase == "BLOCKED_USER":
            phase = (state.get("blocked_from") or {}).get("phase")
        stage = "s2" if phase in ("S2", "DONE") else "s1"

    def row(status: str, ok: bool, detail: str, ratio: float | None = None) -> dict[str, Any]:
        return {"id": kernel_id, "status": status, "ok": ok, "ratio": ratio, "detail": detail}

    sota = record.get("sota")
    best = record.get("best")
    if stage == "s2" and (record.get("no_sota") or sota is None):
        # No SOTA to compare against, but a verified result on the task device
        # is still required: the fallback in ``_recompute_kernel`` keeps the
        # last promotable result for diagnostics, even when it is not eligible.
        if not promotable(best):
            return row("open", False, "no verified result yet")
        if not hardware_ok(best, policy):
            return row("open", False, f"result was measured on {best.get('hardware')!r}, not the task device")
        detail = f"verified result {_fmt(best.get('value'), str(best.get('unit') or ''))}"
        if record.get("no_sota"):
            detail += " (no SOTA reference)"
        return row("measured", True, detail)
    if record.get("no_sota"):
        return row(
            "no_sota",
            True,
            f"no SOTA implementation: {record.get('no_sota_reason') or 'reason not recorded'}",
        )
    if not valid_reference(sota):
        return row("open", False, "no verified SOTA measurement pinned")
    if not hardware_ok(sota, policy):
        return row("open", False, f"SOTA was measured on {sota.get('hardware')!r}, not the task device")
    if not promotable(best):
        return row(
            "open",
            False,
            f"SOTA {_fmt(sota.get('value'), str(sota.get('unit') or ''))}; no verified result yet",
        )
    if not hardware_ok(best, policy):
        return row("open", False, f"result was measured on {best.get('hardware')!r}, not the task device")
    mismatch = comparison_mismatch(best, sota)
    if mismatch is not None:
        return row("open", False, f"best and SOTA are not comparable: {mismatch}")
    ratio = ratio_of(str(sota["direction"]), best.get("value"), sota.get("value"))
    ok = ratio is not None and ratio >= policy["ratio"]
    unit = str(sota.get("unit") or "")
    return row(
        "qualified" if ok else "open",
        ok,
        f"{_pct(ratio)} of SOTA ({_fmt(best.get('value'), unit)} vs {_fmt(sota.get('value'), unit)})",
        ratio,
    )


def kernel_rows(state: Mapping[str, Any], stage: str | None = None) -> list[dict[str, Any]]:
    """One row per planned kernel with the ratio the gate would use."""

    kernels = state.get("kernels") or {}
    return [
        kernel_row(state, kernel_id, kernels[kernel_id] or {}, stage)
        for kernel_id in sorted(kernels)
    ]


def kernels_ready(state: Mapping[str, Any], stage: str | None = None) -> tuple[bool, list[str]]:
    rows = kernel_rows(state, stage)
    if not rows:
        return False, ["no kernels registered in the current plan"]
    failures = [f"{row['id']}: {row['detail']}" for row in rows if not row["ok"]]
    return not failures, failures


def failing_kernel_ids(state: Mapping[str, Any], stage: str | None = None) -> list[str]:
    return [row["id"] for row in kernel_rows(state, stage) if not row["ok"]]


def waiver_grants(state: Mapping[str, Any], stage: str) -> list[Mapping[str, Any]]:
    """Every check the user waived for ``stage``, oldest first."""

    grants = (state.get("waivers") or {}).get(stage)
    if not isinstance(grants, list):
        return []
    return [grant for grant in grants if isinstance(grant, Mapping)]


def waiver_for(state: Mapping[str, Any], stage: str, check: str) -> Mapping[str, Any] | None:
    for grant in reversed(waiver_grants(state, stage)):
        if grant.get("check") == check:
            return grant
    return None


def kernels_waived(state: Mapping[str, Any], stage: str) -> bool:
    """A ``kernels`` waiver covers exactly the kernels that failed when it was granted."""

    grant = waiver_for(state, stage, "kernels")
    if grant is None:
        return False
    failing = failing_kernel_ids(state, stage)
    return bool(failing) and set(failing) <= set(grant.get("kernels") or [])


def accepted_kernel_ids(state: Mapping[str, Any], stage: str | None = None) -> list[str]:
    """The planned kernels that passed the gate: each one is a delivered change."""

    return [row["id"] for row in kernel_rows(state, stage) if row["ok"]]


def kernel_trace_ready(
    state: Mapping[str, Any],
    kernel_id: str,
    record: Mapping[str, Any],
) -> tuple[bool, str]:
    """Whether ``kernel_id`` pins a verifiable swimlane, and why not if it does not."""

    pin = record.get("trace")
    if not isinstance(pin, Mapping):
        return False, "no pinned kernel trace"
    job = pin.get("job")
    directory = str(job.get("dir") or "") if isinstance(job, Mapping) else ""
    if not directory:
        return False, "the pinned kernel trace cites no job directory"
    try:
        kernel_trace_mod.verify_kernel_trace(
            pin, job_directory=directory, kernel=kernel_id
        )
    except StateError as error:
        return False, str(error)
    return True, ""


def missing_kernel_traces(state: Mapping[str, Any]) -> dict[str, str]:
    """Every accepted kernel whose pinned trace is absent or no longer verifies."""

    kernels = state.get("kernels") or {}
    missing: dict[str, str] = {}
    for kernel_id in accepted_kernel_ids(state):
        record = kernels.get(kernel_id)
        ok, gap = kernel_trace_ready(state, kernel_id, record if isinstance(record, Mapping) else {})
        if not ok:
            missing[kernel_id] = gap
    return missing


def traces_waived(state: Mapping[str, Any], missing: Mapping[str, str]) -> bool:
    """A trace waiver covers exactly the accepted kernels missing one in this loop."""

    if not missing:
        return False
    loop = state.get("loop")
    loop_id = loop.get("id") if isinstance(loop, Mapping) else None
    for grant in state.get("trace_waivers") or []:
        if not isinstance(grant, Mapping):
            continue
        if grant.get("loop") != loop_id:
            continue
        if set(missing) <= set(grant.get("kernels") or []):
            return True
    return False


def loop_artifact(state: Mapping[str, Any], loop_id: Any) -> Mapping[str, Any] | None:
    record = ((state.get("artifacts") or {}).get("loops") or {}).get(str(loop_id))
    return record if isinstance(record, Mapping) else None


def artifact_latest(state: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The artifact of the active loop."""

    loop = state.get("loop")
    if not isinstance(loop, Mapping):
        return None
    return loop_artifact(state, loop.get("id"))


def artifact_for(state: Mapping[str, Any], measurement: Any) -> Mapping[str, Any] | None:
    """The artifact a candidate measured, when the digests agree."""

    if not isinstance(measurement, Mapping):
        return None
    record = loop_artifact(state, measurement.get("loop"))
    if record is None or record.get("artifact_sha256") != measurement.get("artifact_sha256"):
        return None
    return record


def artifact_verified(record: Any) -> bool:
    return (
        isinstance(record, Mapping)
        and record.get("verified") is True
        and isinstance(record.get("artifact_sha256"), str)
        and len(record["artifact_sha256"]) == 64
    )


def target_met(state: Mapping[str, Any]) -> bool:
    policy = policy_of(state)
    target = policy.get("target")
    best = (state.get("measurements") or {}).get("best")
    if not _finite(target) or not promotable(best):
        return False
    if policy["direction"] == "higher":
        return float(best["value"]) >= float(target)
    return float(best["value"]) <= float(target)


def paused_hours(state: Mapping[str, Any], at: str, phase: str | None = None) -> float:
    """Hours spent waiting on the user, including an open question."""

    budget = state.get("budget") or {}
    key = "paused_hours" if phase is None else f"paused_{phase.lower()}_hours"
    total = float(budget.get(key, 0.0) or 0.0)
    if state.get("phase") == "BLOCKED_USER":
        origin = state.get("blocked_from") or {}
        if phase is None or origin.get("phase") == phase:
            total += clock.hours_between(origin.get("at"), at)
    return total


def active_hours(state: Mapping[str, Any], at: str, phase: str | None = None) -> float:
    budget = state.get("budget") or {}
    start = state.get("created_at") if phase is None else budget.get(f"stage{phase[1]}_started_at")
    if not start:
        return 0.0
    return max(0.0, clock.hours_between(start, at) - paused_hours(state, at, phase))


def budget_reasons(state: Mapping[str, Any], now: str | None = None) -> list[str]:
    policy = policy_of(state)
    budget = state.get("budget") or {}
    at = now or clock.utcnow()
    reasons: list[str] = []

    total = active_hours(state, at)
    if total >= policy["max_hours"]:
        reasons.append(f"total time {total:.1f}h reached {policy['max_hours']:.0f}h")

    loops = int(budget.get("big_loops", 0) or 0)
    if loops >= policy["max_big_loops"]:
        reasons.append(f"{loops} of {policy['max_big_loops']} big loops used")

    phase = state.get("phase")
    if phase == "BLOCKED_USER":
        phase = (state.get("blocked_from") or {}).get("phase")
    if phase == "S2":
        limit = policy["stage2_hours"] + float(budget.get("stage2_extra_hours", 0.0) or 0.0)
        elapsed = active_hours(state, at, "S2")
        if elapsed >= limit:
            reasons.append(f"stage 2 time {elapsed:.1f}h reached {limit:.1f}h")

    return reasons


def pending_gain(state: Mapping[str, Any]) -> tuple[int, bool] | None:
    """The no-gain count and gain flag the loop at ``DECIDE`` would record.

    The loop compares against the best (or, before any candidate, the
    verified baseline) recorded when it started.
    """

    loop = state.get("loop")
    if not isinstance(loop, Mapping) or state.get("stage") != "DECIDE":
        return None
    policy = policy_of(state)
    best = (state.get("measurements") or {}).get("best")
    gained = bool(
        promotable(best)
        and best.get("loop") == loop.get("id")
        and gain_ok(policy["direction"], loop.get("baseline_best"), best["value"], policy["noise_pct"])
    )
    recorded = int((state.get("budget") or {}).get("no_gain_rounds", 0) or 0)
    return (0 if gained else recorded + 1), gained


def stop_rule_met(state: Mapping[str, Any], now: str | None = None) -> tuple[bool, str]:
    policy = policy_of(state)
    budget = state.get("budget") or {}
    parts: list[str] = []
    pending = pending_gain(state)
    no_gain = pending[0] if pending else int(budget.get("no_gain_rounds", 0) or 0)
    if no_gain >= policy["no_gain_rounds"]:
        parts.append(f"{no_gain} consecutive loop(s) without a measurable gain")
    parts.extend(budget_reasons(state, now))
    return bool(parts), "; ".join(parts)
