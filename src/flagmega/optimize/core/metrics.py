# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared numerical comparisons and acceptance settings."""

from __future__ import annotations

import math
import statistics as _statistics
from collections.abc import Mapping
from typing import Any, TypeGuard

from flagmega.optimize.core.errors import StateError

GATE_SCHEMA = "flagmega.optimize.gate/v1"
DECISION_SCHEMA = "flagmega.optimize.decision/v1"
GATE_STAGES = ("s0", "s1", "s2", "done")
WAIVABLE_GATES = ("s1", "s2")
STATISTICS = ("median", "mean")
MIN_RUNS = 2
S1_OUTCOMES = ("s1_pass", "s1_blocked")
S2_OUTCOMES = ("s2_done", "s2_stalled", "s2_budget", "continue")
E2E_KINDS = ("baseline", "sota_e2e", "candidate")
KERNEL_KINDS = ("sota_per_op", "kernel_result")
INTEGRITY_CHECKS = ("best", "kernels", "artifact", "hardware", "generalization", "architecture")

#: Checks no answer can waive: shipping needs a verified best, a verified
#: artifact, and numbers from the task device; completion is decided by the
#: target or a stop rule, never by a waiver.
UNWAIVABLE_CHECKS = ("best", "artifact", "hardware", "generalization", "architecture", "completion")


def _finite(value: Any) -> TypeGuard[int | float]:
    return type(value) in (int, float) and math.isfinite(value)


def summarize(runs: Any, statistic: str = "median") -> float:
    """The comparison value of ``runs`` under ``statistic``."""

    if statistic not in STATISTICS:
        raise StateError(f"statistic must be one of {', '.join(STATISTICS)}")
    if not isinstance(runs, list) or not runs or not all(_finite(item) for item in runs):
        raise StateError("runs must be a non-empty list of finite numbers")
    if statistic == "mean":
        return float(_statistics.fmean(runs))
    return float(_statistics.median(runs))


def same_value(left: float, right: float) -> bool:
    return abs(float(left) - float(right)) <= 1e-9 * max(1.0, abs(float(right)))


def ratio_of(direction: str, value: Any, reference: Any) -> float | None:
    """``value`` as a fraction of ``reference`` in the metric's direction."""

    if direction == "higher":
        if not _finite(reference) or reference <= 0 or not _finite(value):
            return None
        return float(value) / float(reference)
    if direction == "lower":
        if not _finite(value) or value <= 0 or not _finite(reference):
            return None
        return float(reference) / float(value)
    raise StateError(f"unknown metric direction {direction!r}")


def gain_ok(direction: str, old: Any, new: Any, noise_pct: float) -> bool:
    """True when ``new`` beats ``old`` by more than the configured noise."""

    if not _finite(new):
        return False
    if not _finite(old):
        return True
    margin = max(float(noise_pct), 0.0) / 100.0
    if direction == "higher":
        return float(new) > float(old) * (1.0 + margin)
    if direction == "lower":
        return float(new) < float(old) * (1.0 - margin)
    raise StateError(f"unknown metric direction {direction!r}")


def policy_of(state: Mapping[str, Any]) -> dict[str, Any]:
    raw = state.get("policy") or {}
    direction = str(raw.get("direction", "higher"))
    if direction not in ("higher", "lower"):
        raise StateError(f"policy.direction must be higher or lower, got {direction!r}")
    return {
        "metric": str(raw.get("metric", "")),
        "unit": str(raw.get("unit", "")),
        "boundary": str(raw.get("boundary", "")),
        "precision": str(raw.get("precision", "")),
        "direction": direction,
        "ratio": float(raw.get("ratio", 0.95)),
        "target": raw.get("target"),
        "noise_pct": float(raw.get("noise_pct", 2.0)),
        "stage1_hours": float(raw.get("stage1_hours", 24.0)),
        "stage2_hours": float(raw.get("stage2_hours", 72.0)),
        "max_big_loops": int(raw.get("max_big_loops", 12)),
        "max_attempts_per_kernel": int(raw.get("max_attempts_per_kernel", 4)),
        "max_parallel_jobs": int(raw.get("max_parallel_jobs", 2)),
        "no_gain_rounds": int(raw.get("no_gain_rounds", 3)),
        "max_hours": float(raw.get("max_hours", 96.0)),
        "device": raw.get("device") or {},
        "workload": raw.get("workload") or {},
        "verifier": str(raw.get("verifier", "async")),
    }


def runs_consistent(measurement: Any) -> bool:
    """The value is the declared statistic of at least two finite runs."""

    if not isinstance(measurement, Mapping):
        return False
    runs = measurement.get("runs")
    if not isinstance(runs, list) or len(runs) < MIN_RUNS:
        return False
    try:
        derived = summarize(runs, str(measurement.get("statistic") or "median"))
    except StateError:
        return False
    return _finite(measurement.get("value")) and same_value(measurement["value"], derived)


def valid_reference(measurement: Any) -> TypeGuard[Mapping[str, Any]]:
    """Verified, consistent with its runs, and not numerically failed."""

    return (
        isinstance(measurement, Mapping)
        and measurement.get("status") == "verified"
        and measurement.get("numerics") != "fail"
        and runs_consistent(measurement)
    )


def promotable(measurement: Any) -> TypeGuard[Mapping[str, Any]]:
    """A result may become ``best`` only when verified with passing numerics."""

    return valid_reference(measurement) and measurement.get("numerics") == "pass"


def _metadata_ok(measurement: Any) -> bool:
    if not isinstance(measurement, Mapping):
        return False
    return all(
        isinstance(measurement.get(key), str) and measurement[key].strip()
        for key in ("boundary", "hardware", "unit")
    )


def hardware_ok(measurement: Any, policy: Mapping[str, Any]) -> bool:
    expected = str((policy.get("device") or {}).get("model") or "").strip().lower()
    actual = str((measurement or {}).get("hardware") or "").strip().lower()
    return bool(expected) and expected in actual


def comparison_mismatch(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    """Why two measurements cannot be compared, or ``None`` when they can."""

    for key in ("metric", "unit", "direction", "boundary"):
        if left.get(key) != right.get(key):
            return f"{key} mismatch: {left.get(key)!r} vs {right.get(key)!r}"
    for key in ("precision", "workload"):
        if (key in left or key in right) and left.get(key) != right.get(key):
            return f"{key} mismatch: {left.get(key)!r} vs {right.get(key)!r}"
    return None


def _fmt(value: Any, unit: str = "") -> str:
    if not _finite(value):
        return "n/a"
    text = f"{float(value):.4g}"
    return f"{text} {unit}".strip() if unit else text


def _pct(ratio: float | None) -> str:
    if ratio is None:
        return "n/a"
    return f"{ratio * 100:.1f}%"


def kernel_row(
    state: Mapping[str, Any],
    kernel_id: str,
    record: Mapping[str, Any],
    stage: str | None = None,
) -> dict[str, Any]:
    """The gate's view of one planned kernel."""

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
