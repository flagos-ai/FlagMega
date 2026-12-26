# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate stage-specific optimization prerequisites."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from flagmega.optimize import profile as profile_mod
from flagmega.optimize.gate_checks.metrics import (
    MIN_RUNS,
    _finite,
    _metadata_ok,
    comparison_mismatch,
    hardware_ok,
    promotable,
    ratio_of,
    runs_consistent,
    valid_reference,
)


def _fmt(value: Any, unit: str = "") -> str:
    if not _finite(value):
        return "n/a"
    text = f"{float(value):.4g}"
    return f"{text} {unit}".strip() if unit else text


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "n/a"
    return f"{ratio * 100:.1f}%"


def _check(checks: list[dict[str, Any]], ident: str, ok: bool, detail: str, **extra: Any) -> None:
    entry = {"id": ident, "ok": bool(ok), "detail": detail}
    entry.update(extra)
    checks.append(entry)


def _measurement_detail(name: str, measurement: Mapping[str, Any] | None, unit: str) -> str:
    if not isinstance(measurement, Mapping):
        return f"no {name} measurement recorded"
    runs = measurement.get("runs") or []
    detail = (
        f"{name} {_fmt(measurement.get('value'), unit)} "
        f"({measurement.get('status', 'unknown')}, {len(runs)} run(s) on {measurement.get('hardware', '?')})"
    )
    if measurement.get("numerics") == "fail":
        detail += "; numerics failed"
    elif runs and not runs_consistent(measurement):
        detail += "; value is not the declared statistic of at least two runs"
    return detail


def _sha256(value: Any) -> bool:
    """True when ``value`` is a lowercase sha256 hex digest."""

    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _baseline_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    baseline = (state.get("measurements") or {}).get("baseline")
    unit = policy["unit"]
    _check(checks, "baseline", isinstance(baseline, Mapping), _measurement_detail("baseline", baseline, unit))
    ok = valid_reference(baseline) and _metadata_ok(baseline)
    _check(
        checks,
        "baseline_verified",
        ok,
        _measurement_detail("baseline", baseline, unit) if baseline else "no verified baseline",
    )
    runs = (baseline or {}).get("runs") or []
    _check(
        checks,
        "baseline_runs",
        len(runs) >= MIN_RUNS,
        f"{len(runs)} run(s); at least {MIN_RUNS} are required before timing is trusted",
    )
    _check(
        checks,
        "baseline_hardware",
        hardware_ok(baseline, policy),
        f"baseline hardware {(baseline or {}).get('hardware', '?')!r} must name "
        f"{(policy.get('device') or {}).get('model', '?')!r}",
    )
    digest = (baseline or {}).get("artifact_sha256")
    named = _sha256(digest)
    _check(
        checks,
        "baseline_artifact",
        named,
        f"baseline artifact sha256 {str(digest)[:12]}"
        if named
        else "the baseline names no artifact digest, so PROFILE has nothing to profile; "
        "record the baseline again with --artifact-sha256 <sha256 of artifact.json>",
    )


def _hardware_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    measurements = state.get("measurements") or {}
    named = {
        "baseline": measurements.get("baseline"),
        "sota_e2e": measurements.get("sota_e2e"),
        "best": measurements.get("best"),
    }
    missing = [name for name, item in named.items() if isinstance(item, Mapping) and not hardware_ok(item, policy)]
    _check(
        checks,
        "hardware",
        not missing,
        "all measurements match the requested device"
        if not missing
        else "measurement(s) on another device: " + ", ".join(missing),
    )


def _artifact_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize.gate_checks.progress import artifact_for, artifact_verified

    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best)
    if not isinstance(best, Mapping):
        detail, ok = "no best candidate, so no artifact to ship", False
    elif record is None:
        detail, ok = f"best {best.get('id')} has no recorded artifact for loop {best.get('loop')}", False
    elif not artifact_verified(record):
        detail, ok = f"artifact {record.get('path')} did not pass `flagmega artifact verify`", False
    else:
        detail = f"artifact {record.get('path')} (sha256 {str(record['artifact_sha256'])[:12]}) verified"
        ok = True
    _check(checks, "artifact", ok, detail)


def _generalization_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize.gate_checks.progress import artifact_for, artifact_latest

    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best)
    if record is None:
        record = artifact_latest(state)
    evidence = (record or {}).get("generalization", state.get("generalization"))
    if evidence is None:
        _check(checks, "generalization", False, "artifact has no generalization evidence")
        return
    ok = isinstance(evidence, Mapping) and evidence.get("ok") is True
    summary = evidence.get("summary") if isinstance(evidence, Mapping) else None
    _check(checks, "generalization", ok, str(summary or "generalization evidence is incomplete"))


def _architecture_check(state: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize.gate_checks.progress import artifact_for, artifact_latest

    best = (state.get("measurements") or {}).get("best")
    record = artifact_for(state, best) or artifact_latest(state) or {}
    if "architecture" not in record and "architecture" not in state:
        _check(checks, "architecture", False, "artifact has no architecture evidence")
        return
    evidence = record.get("architecture", state.get("architecture"))
    ok = isinstance(evidence, Mapping) and evidence.get("ok") is True
    summary = evidence.get("summary") if isinstance(evidence, Mapping) else None
    _check(checks, "architecture", ok, str(summary or "architecture evidence is incomplete"))


def _profile_digests(state: Mapping[str, Any]) -> set[str]:
    """Every artifact digest this run has recorded: the baseline and its loops."""

    digests: set[str] = set()
    baseline = (state.get("measurements") or {}).get("baseline")
    if isinstance(baseline, Mapping):
        digest = baseline.get("artifact_sha256")
        if isinstance(digest, str):
            digests.add(digest)
    artifacts = (state.get("artifacts") or {}).get("loops") or {}
    for record in artifacts.values():
        if isinstance(record, Mapping):
            digest = record.get("artifact_sha256")
            if isinstance(digest, str):
                digests.add(digest)
    return digests


def _profile_check(
    state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]
) -> None:
    """The profile is what the plan was built on, so it must be real evidence.

    The record is written by ``_record_profile`` only from a succeeded job, but
    the gate re-checks the parts later edits could invalidate: the job receipt
    still stands, the table is large enough to be stable, profiling did not
    distort the workload, and the profiled artifact is one of this run's own.
    """

    record = state.get("profile")
    if not isinstance(record, Mapping):
        _check(
            checks,
            "profile",
            False,
            "no profile was recorded; `flagmega opt profile capture` must run in a job before planning",
        )
        return
    problems: list[str] = []
    job_id = record.get("job")
    job = (state.get("jobs") or {}).get(job_id) if isinstance(job_id, str) else None
    if not isinstance(job, Mapping):
        problems.append(f"it cites job {job_id!r}, which was never recorded")
    else:
        if job.get("status") != "succeeded" or job.get("exit_code") != 0:
            problems.append(
                f"job {job_id} ended as {job.get('status')!r} (exit {job.get('exit_code')!r})"
            )
        if not job.get("loop"):
            problems.append(f"job {job_id} was not dispatched inside a loop")
    raw_hotspots = record.get("hotspots")
    hotspots = [str(name) for name in raw_hotspots] if isinstance(raw_hotspots, list) else []
    if not hotspots:
        problems.append("it derived no hotspots")
    steps = record.get("steps")
    step_count = steps if type(steps) is int else 0
    if step_count < profile_mod.MIN_STEPS:
        problems.append(f"it used {steps!r} step(s); at least {profile_mod.MIN_STEPS} are required")
    overhead = record.get("overhead_pct")
    overhead_pct = float(overhead) if _finite(overhead) else 0.0
    if not _finite(overhead) or overhead_pct > profile_mod.MAX_OVERHEAD_PCT:
        problems.append(
            f"profiling overhead {overhead!r}% exceeds {profile_mod.MAX_OVERHEAD_PCT:.0f}%"
        )
    digest = record.get("artifact_sha256")
    if not isinstance(digest, str) or digest not in _profile_digests(state):
        problems.append("the profiled artifact is not one this run recorded")
    if not hardware_ok({"hardware": record.get("device")}, policy):
        problems.append(f"it ran on {record.get('device')!r}, not the task device")

    if problems:
        _check(checks, "profile", False, "the recorded profile cannot be used: " + "; ".join(problems))
        return
    _check(
        checks,
        "profile",
        True,
        f"{len(hotspots)} hotspot(s) from {step_count} step(s) at {overhead_pct:.1f}% overhead "
        f"on {record.get('device')}: " + ", ".join(hotspots),
    )


def _s0_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    _baseline_checks(state, policy, checks)
    _hardware_checks(state, policy, checks)


def _s1_checks(state: Mapping[str, Any], policy: Mapping[str, Any], checks: list[dict[str, Any]]) -> None:
    from flagmega.optimize.gate_checks.progress import kernels_ready

    measurements = state.get("measurements") or {}
    unit = policy["unit"]
    sota = measurements.get("sota_e2e")
    best = measurements.get("best")

    _profile_check(state, policy, checks)
    _check(
        checks,
        "sota_e2e",
        valid_reference(sota) and _metadata_ok(sota),
        _measurement_detail("SOTA e2e", sota, unit),
    )
    _check(checks, "best", promotable(best), _measurement_detail("best", best, unit))

    if valid_reference(sota) and promotable(best):
        mismatch = comparison_mismatch(
            {**best, "direction": policy["direction"]}, {**sota, "direction": policy["direction"]}
        )
        ratio = ratio_of(policy["direction"], best["value"], sota["value"])
        if mismatch is not None:
            _check(checks, "e2e_ratio", False, f"best and SOTA e2e are not comparable: {mismatch}")
        else:
            _check(
                checks,
                "e2e_ratio",
                ratio is not None and ratio >= policy["ratio"],
                f"{_fmt(best['value'], unit)} / {_fmt(sota['value'], unit)} = "
                f"{_pct(ratio)} (need {policy['ratio'] * 100:.1f}%)",
            )
    else:
        _check(checks, "e2e_ratio", False, "cannot compute a ratio without a verified best and SOTA e2e")

    ready, failures = kernels_ready(state, "s1")
    _check(
        checks,
        "kernels",
        ready,
        "every planned kernel is at or above the ratio, or has no SOTA implementation"
        if ready
        else "; ".join(failures),
    )
    _artifact_check(state, checks)
    _generalization_check(state, checks)
    _architecture_check(state, checks)

    plan = state.get("plan") or {}
    kernels = state.get("kernels") or {}
    _check(
        checks,
        "plan",
        bool(plan.get("document")) and bool(kernels),
        f"{len(kernels)} kernel(s) registered in the plan" if kernels else "no plan with kernels was recorded",
    )
    exempt = sorted(kernel_id for kernel_id, record in kernels.items() if (record or {}).get("no_sota"))
    if exempt:
        _check(
            checks,
            "no_sota",
            True,
            "excluded from the per-operator gate: " + ", ".join(exempt),
            informational=True,
        )
    _hardware_checks(state, policy, checks)


def _s2_checks(
    state: Mapping[str, Any],
    policy: Mapping[str, Any],
    checks: list[dict[str, Any]],
    at: str,
) -> None:
    from flagmega.optimize.gate_checks.progress import kernels_ready, stop_rule_met, target_met

    measurements = state.get("measurements") or {}
    unit = policy["unit"]
    best = measurements.get("best")

    _profile_check(state, policy, checks)
    _check(checks, "best", promotable(best), _measurement_detail("best", best, unit))
    ready, failures = kernels_ready(state, "s2")
    _check(
        checks,
        "kernels",
        ready,
        "every planned kernel has a verified result or is exempt" if ready else "; ".join(failures),
    )
    _artifact_check(state, checks)
    _generalization_check(state, checks)
    _architecture_check(state, checks)
    _hardware_checks(state, policy, checks)

    target = policy.get("target")
    if _finite(target):
        target_ok = target_met(state)
        _check(
            checks,
            "target",
            target_ok,
            f"best {_fmt((best or {}).get('value'), unit)} vs target {_fmt(target, unit)}",
            informational=True,
        )
    else:
        target_ok = False
        _check(checks, "target", False, "no target was set; completion depends on the stop rule", informational=True)

    stop_ok, stop_detail = stop_rule_met(state, at)
    _check(checks, "stop_rule", stop_ok, stop_detail or "no stop condition fired", informational=True)
    _check(
        checks,
        "completion",
        target_ok or stop_ok,
        "target reached" if target_ok else (stop_detail or "target not reached and no stop condition fired"),
        informational=True,
    )
