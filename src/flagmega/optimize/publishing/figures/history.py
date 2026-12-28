# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Summarize optimization loop history from measurements."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.core.errors import FigureError
from flagmega.optimize.publishing.figures.operators import kernel_records
from flagmega.optimize.publishing.figures.provenance import THROUGHPUT_METRIC, THROUGHPUT_UNIT, _base
from flagmega.optimize.render import workspace as renderer


def _measured(item: Mapping[str, Any] | None) -> bool:
    """Verified and consistent with its runs; an unverified number never reaches a figure."""

    return gates.valid_reference(item)


def _better(direction: str, value: float, than: float) -> bool:
    return value > than if direction == "higher" else value < than


def _tokens_per_step(policy: Mapping[str, Any]) -> float:
    """Tokens one timed step emits, from the workload the task froze.

    Decode emits one token per sequence per step, so the batch is what one
    timed step produces; a task without a declared batch is one stream.
    """

    workload = policy.get("workload") or {}
    tokens = workload.get("batch", 1)
    if type(tokens) not in (int, float) or not math.isfinite(tokens) or tokens <= 0:
        raise FigureError(f"a throughput figure needs a positive workload.batch; the task declares {tokens!r}")
    return float(tokens)


def _throughput_point(
    measurement: Mapping[str, Any], tokens_per_step: float
) -> tuple[float, dict[str, Any]] | str:
    """One measurement as a tokens/s point, or the reason it cannot be plotted."""

    timings = measurement.get("runs_ms")
    if not isinstance(timings, list) or not timings:
        return "the measurement recorded no per-run times; re-verify it from a timing job"
    statistic = str(measurement.get("statistic") or "median")
    if statistic not in gates.STATISTICS:
        return f"the measurement uses the unknown statistic {statistic!r}"
    rates: list[float] = []
    for index, timing in enumerate(timings, start=1):
        if type(timing) not in (int, float) or not math.isfinite(timing) or timing <= 0:
            return f"run {index} records the invalid time {timing!r}"
        rates.append(tokens_per_step * 1000.0 / float(timing))
    value = gates.summarize(rates, statistic)
    return value, {
        "kind": "throughput",
        "statistic": statistic,
        "tokens_per_step": tokens_per_step,
        "runs_ms": [float(timing) for timing in timings],
        "source_metric": str(measurement.get("metric") or ""),
        "source_unit": str(measurement.get("unit") or ""),
        "source_value": float(measurement["value"]),
    }


def _clean_note(text: Any) -> str:
    value = " ".join(str(text or "").split()).strip()
    return value.rstrip(".")


def _baseline_improvement(baseline: Mapping[str, Any]) -> str:
    note = _clean_note(baseline.get("note"))
    return note or "Starting baseline"


def _loop_kernel_highlights(state: Mapping[str, Any], loop_id: str) -> list[str]:
    highlights: list[str] = []
    for kernel_id, record in sorted(kernel_records(state).items()):
        results = [
            item
            for item in (record.get("results") or [])
            if isinstance(item, Mapping)
            and item.get("loop") == loop_id
            and _measured(item)
            and item.get("numerics") != "fail"
        ]
        if not results:
            continue
        direction = str(results[0].get("direction") or "lower")
        best = results[0]
        for item in results[1:]:
            if _better(direction, float(item["value"]), float(best["value"])):
                best = item
        note = _clean_note(best.get("note"))
        if note.lower().startswith("attempt ") and ":" in note:
            note = note.split(":", 1)[1].strip()
        if note:
            highlights.append(f"{kernel_id} ({note})")
    return highlights


def _loop_improvement(
    state: Mapping[str, Any],
    loop_id: str,
    entry: Mapping[str, Any],
    best_candidate: Mapping[str, Any] | None,
) -> str:
    parts: list[str] = []
    cand_note = _clean_note((best_candidate or {}).get("note"))
    if cand_note:
        parts.append(cand_note)
    kernel_highlights = _loop_kernel_highlights(state, loop_id)
    if kernel_highlights:
        parts.append("kernels: " + "; ".join(kernel_highlights))
    if parts:
        return " | ".join(parts)
    return _clean_note(entry.get("rationale") or entry.get("outcome")) or f"Loop {loop_id}"


def _history(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    """One point per closed big loop, plotted in tokens/s with a Main optimization table.

    A point is "achieved" only when it beats the previous achieved point by more
    than the task's noise band, which is the same rule that moves ``best``; the
    achievement status stays on the task metric, while the plotted value is the
    recorded statistic of the raw times, so a bandwidth or latency target still
    yields a throughput curve.
    """

    policy = gates.policy_of(state)
    direction = policy["direction"]
    direct = policy.get("workload", {}).get("mode") in ("inference", "prefill")
    metric = policy["metric"] if direct else THROUGHPUT_METRIC
    unit = policy["unit"] if direct else THROUGHPUT_UNIT
    description = ("Each point is its measurement's recorded statistic" if direct else
                   "Each point is its measurement's statistic of tokens per step over the recorded times")
    tokens = None if direct else _tokens_per_step(policy)

    def plot_point(measurement):
        return (float(measurement["value"]), None) if direct else _throughput_point(measurement, tokens)
    baseline = state["measurements"].get("baseline")
    if not _measured(baseline):
        return None
    candidates = [item for item in state["measurements"].get("candidates") or [] if _measured(item)]
    series = "best verified"
    rows: list[dict[str, Any]] = []
    labels = {"0": "baseline"}
    milestones: list[dict[str, Any]] = []

    baseline_summary = _baseline_improvement(baseline)
    baseline_point = plot_point(baseline)
    if isinstance(baseline_point, str):
        rows.append(
            {
                "label": series,
                "x": 0,
                "value": None,
                "reason": baseline_point,
                "point_id": "baseline",
                "main_improvement": baseline_summary,
            }
        )
        chain: list[tuple[int, float, str]] = []
    else:
        plotted, derivation = baseline_point
        rows.append(
            {
                "label": series,
                "x": 0,
                "value": plotted,
                "status": "measured",
                "measurement_ids": [baseline["id"]],
                "point_id": "baseline",
                "main_improvement": baseline_summary,
                "derivation": derivation,
            }
        )
        chain = [(0, plotted, "baseline")]

    previous_value = float(baseline["value"])
    for index, entry in enumerate(state.get("history") or [], start=1):
        loop = str(entry.get("loop"))
        labels[str(index)] = loop
        measured = [item for item in candidates if item.get("loop") == loop]
        if not measured:
            rows.append({
                "label": series,
                "x": index,
                "value": None,
                "point_id": loop,
                "main_improvement": _loop_improvement(state, loop, entry, None),
                "reason": f"{loop} closed as {entry.get('outcome')} without a verified candidate",
            })
            continue
        best = measured[0]
        for item in measured[1:]:
            if _better(direction, float(item["value"]), float(best["value"])):
                best = item
        value = float(best["value"])
        achieved = gates.gain_ok(direction, previous_value, value, policy["noise_pct"])
        improvement = _loop_improvement(state, loop, entry, best)
        point = plot_point(best)
        if isinstance(point, str):
            rows.append({"label": series, "x": index, "value": None, "reason": point,
                         "point_id": loop, "main_improvement": improvement})
        else:
            plotted, derivation = point
            row: dict[str, Any] = {
                "label": series,
                "x": index,
                "value": plotted,
                "measurement_ids": [best["id"]],
                "point_id": loop,
                "main_improvement": improvement,
                "derivation": derivation,
            }
            if achieved and chain:
                baseline_x, baseline_value, baseline_id = chain[-1]
                row["status"] = "achieved"
                milestones.append(
                    {
                        "milestone_id": f"m{len(milestones):03d}",
                        "revision_id": f"r{index:03d}",
                        "series": series,
                        "point_x": index,
                        "baseline_point_x": baseline_x,
                        "baseline_id": baseline_id,
                        "baseline_value": baseline_value,
                        "value": plotted,
                        "main_improvement": improvement,
                        "status": "achieved",
                    }
                )
                chain.append((index, plotted, loop))
            else:
                row["status"] = "no_gain" if not achieved else "measured"
            rows.append(row)
        if achieved:
            previous_value = value

    document = _base(
        state,
        "history",
        snapshot,
        sources,
        title="End-to-end result per big loop",
        metric=metric,
        unit=unit,
        x_axis="milestone",
        direction=direction if direct else "higher",
        uncertainty_method=(
            f"{description}; "
            f"a gain within {policy['noise_pct']:g}% of the task metric is no-gain"
        ),
        rows=rows,
        x_labels=labels,
        milestones=milestones,
    )
    selected = {point["point_id"]: point for point in renderer.performance_points(document)}
    revision_table: list[dict[str, Any]] = []
    for row in rows:
        pid = str(row.get("point_id") or labels.get(str(row["x"]), row["x"]))
        summary = str(row.get("main_improvement") or "Optimization summary pending")
        if pid in selected:
            point = selected[pid]
            revision_table.append(
                {
                    "point_id": pid,
                    "value": point["value"],
                    "measurement_ids": point.get("measurement_ids"),
                    "main_improvement": point["main_improvement"],
                }
            )
        else:
            status_text = str(
                row.get("reason")
                or f"unchanged ({row['value']:.6f} {unit}; {row.get('status', 'no_gain')})"
            )
            revision_table.append(
                {
                    "point_id": pid,
                    "value": None,
                    "model_status": status_text,
                    "main_improvement": summary,
                }
            )
    document["revision_table"] = revision_table
    return document


def _bars(
    state: Mapping[str, Any],
    snapshot: Path,
    sources: Path,
    *,
    title: str,
    metric: str,
    unit: str,
    scenario: str,
    entries: Sequence[tuple[str, Mapping[str, Any] | None, str]],
    aggregation: str,
    tokens_per_step: float | None = None,
) -> dict[str, Any] | None:
    rows = []
    for label, item, missing in entries:
        if _measured(item):
            if tokens_per_step is None:
                rows.append({"scenario": scenario, "label": label, "value": float(item["value"]),
                             "status": "measured", "measurement_ids": [item["id"]]})
                continue
            point = _throughput_point(item, tokens_per_step)
            if isinstance(point, str):
                rows.append({"scenario": scenario, "label": label, "value": None, "reason": point})
            else:
                value, derivation = point
                rows.append({"scenario": scenario, "label": label, "value": value, "status": "measured",
                             "measurement_ids": [item["id"]], "derivation": derivation})
        else:
            rows.append({"scenario": scenario, "label": label, "value": None, "reason": missing})
    if not any(row["value"] is not None for row in rows):
        return None
    return _base(
        state,
        "backends",
        snapshot,
        sources,
        title=title,
        metric=metric,
        unit=unit,
        x_axis="scenario",
        uncertainty_method=aggregation,
        scenarios=[scenario],
        frameworks=[label for label, _, _ in entries],
        rows=rows,
    )
