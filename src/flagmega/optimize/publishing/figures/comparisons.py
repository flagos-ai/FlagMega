# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build end-to-end timing comparisons from scenario inputs."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.publishing.figures.history import _bars, _measured, _tokens_per_step
from flagmega.optimize.publishing.figures.operators import _probed_unavailable_backends
from flagmega.optimize.publishing.figures.provenance import (
    PHASES,
    PREFILL_THROUGHPUT_METRIC,
    SCENARIO_BREAKDOWN_SCHEMA,
    THROUGHPUT_METRIC,
    THROUGHPUT_UNIT,
    _base,
    _sha256,
)
from flagmega.optimize.publishing.figures.scenarios import (
    _embedded_number_key,
    _job_scenario_timings,
    _phase_scenario_timings,
)


def _comparison(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    policy = gates.policy_of(state)
    measurements = state["measurements"]
    best = measurements.get("best")
    sota = measurements.get("sota_e2e")
    sota_label = str(sota["software"]) if isinstance(sota, Mapping) and sota.get("software") else "SOTA"
    unavailable = _probed_unavailable_backends(state, sota if isinstance(sota, Mapping) else None)
    entries: list[tuple[str, Mapping[str, Any] | None, str]] = [
        ("FlagMega", best, "no verified best yet"),
        (sota_label, sota, "no verified SOTA measurement recorded"),
        *unavailable,
    ]
    mode = policy.get("workload", {}).get("mode")
    if mode == "inference":
        return _bars(
            state, snapshot, sources, title="Backend comparison", metric=policy["metric"], unit=policy["unit"],
            scenario=str(state.get("task")), entries=entries, aggregation="Recorded statistic of each measurement",
        )
    prefill_mode = mode == "prefill"
    tokens_per_step = 1.0 if prefill_mode else _tokens_per_step(policy)
    chart_metric = policy["metric"] if prefill_mode else THROUGHPUT_METRIC
    chart_unit = policy["unit"] if prefill_mode else THROUGHPUT_UNIT
    aggregation = (
        f"Each bar is the recorded statistic of one verified measurement converted to {chart_unit}; "
        "no interval is drawn"
    )
    best_res = _job_scenario_timings(state, best if isinstance(best, Mapping) else None)
    sota_res = _job_scenario_timings(state, sota if isinstance(sota, Mapping) else None)
    best_scenarios, best_meta = best_res if best_res is not None else (None, {})
    sota_scenarios, sota_meta = sota_res if sota_res is not None else (None, {})
    if best_scenarios is not None or sota_scenarios is not None:
        scenarios: list[str] = []
        for group in (best_scenarios or [], sota_scenarios or []):
            for name, _ in group:
                if name not in scenarios:
                    scenarios.append(name)
        breakdown_measurements: dict[str, Any] = {}
        for item, group, meta in ((best, best_scenarios, best_meta), (sota, sota_scenarios, sota_meta)):
            if isinstance(item, Mapping) and group is not None and [name for name, _ in group] == scenarios:
                breakdown_measurements[str(item["id"])] = {
                    **meta,
                    "scenarios": {name: {"runs_ms": runs} for name, runs in group},
                }
        if breakdown_measurements:
            rows: list[dict[str, Any]] = []
            for scenario in scenarios:
                for label, item, missing in entries:
                    if not isinstance(item, Mapping) or not _measured(item):
                        rows.append({"scenario": scenario, "label": label, "value": None, "reason": missing})
                        continue
                    item_id = str(item["id"])
                    entry = breakdown_measurements.get(item_id)
                    if entry is None or scenario not in entry["scenarios"]:
                        rows.append(
                            {
                                "scenario": scenario,
                                "label": label,
                                "value": None,
                                "reason": f"no verified {scenario} timing breakdown recorded",
                            }
                        )
                        continue
                    statistic = str(item.get("statistic") or "median")
                    scenario_runs = entry["scenarios"][scenario]["runs_ms"]
                    rates = [tokens_per_step * 1000.0 / float(ms) for ms in scenario_runs]
                    value = gates.summarize(rates, statistic)
                    rows.append(
                        {
                            "scenario": scenario,
                            "label": label,
                            "value": value,
                            "status": "measured",
                            "measurement_ids": [item_id],
                            "derivation": {
                                "kind": "throughput",
                                "scenario": scenario,
                                "scenario_runs_ms": [float(ms) for ms in scenario_runs],
                                "statistic": statistic,
                                "tokens_per_step": tokens_per_step,
                                "runs_ms": [float(ms) for ms in item["runs_ms"]],
                                "source_metric": str(item.get("metric") or ""),
                                "source_unit": str(item.get("unit") or ""),
                                "source_value": float(item["value"]),
                            },
                        }
                    )
            if any(row["value"] is not None for row in rows):
                breakdown_doc = {
                    "schema": SCENARIO_BREAKDOWN_SCHEMA,
                    "scenarios": scenarios,
                    "measurements": breakdown_measurements,
                }
                breakdown_bytes = (
                    json.dumps(breakdown_doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
                ).encode("utf-8")
                data_dir = sources.parent / "data"
                data_dir.mkdir(parents=True, exist_ok=True)
                copy = data_dir / "comparison-scenarios.json"
                if not copy.is_file() or copy.read_bytes() != breakdown_bytes:
                    copy.write_bytes(breakdown_bytes)
                x_axis = (
                    "MTP depth" if all(name.startswith("mtp=") for name in scenarios)
                    else "prompt length" if all(name.startswith("P=") for name in scenarios)
                    else "scenario"
                )
                document = _base(
                    state,
                    "backends",
                    snapshot,
                    sources,
                    title="Backend comparison",
                    metric=chart_metric,
                    unit=chart_unit,
                    x_axis=x_axis,
                    uncertainty_method=aggregation,
                    scenarios=scenarios,
                    frameworks=[label for label, _, _ in entries],
                    rows=rows,
                )
                document["provenance"].append(
                    {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(breakdown_bytes)}
                )
                return document
    return _bars(
        state,
        snapshot,
        sources,
        title="Backend comparison",
        metric=chart_metric,
        unit=chart_unit,
        scenario=str(state.get("task")),
        entries=entries,
        aggregation="Recorded statistic of each measurement" if prefill_mode else aggregation,
        tokens_per_step=None if prefill_mode else tokens_per_step,
    )


def _external_scenario_stacks(sota, meta, taken_labels):
    """Read measured alternatives from the selected SOTA job's timing document."""

    all_stacks = meta.get("all_stacks")
    if not isinstance(all_stacks, Mapping):
        return {}
    selected_software = (sota.get("software"), meta.get("software"))
    selected_key = meta.get("selected_stack")
    seen = {label.casefold() for label in taken_labels}
    extras = {}
    for key, stack in sorted(all_stacks.items()):
        if key == selected_key or not isinstance(stack, Mapping):
            continue
        software = stack.get("software")
        if not selected_key and isinstance(software, str) and software in selected_software:
            continue
        label = str(stack.get("label") or software or key).strip()
        if not label or label.casefold() in seen:
            continue
        timings = _phase_scenario_timings(stack, len(sota["runs_ms"]))
        if timings is None or not all(timings.values()):
            continue
        extras[label] = timings
        seen.add(label.casefold())
    return extras


def _phased_scenario_row(label, scenario, measurement, entry, missing):
    row = {"scenario": scenario, "label": label, "value": None}
    if entry is None or scenario not in entry["scenarios"]:
        return {**row, "reason": missing}
    scenario_runs = entry["scenarios"][scenario]["runs_ms"]
    statistic = str(measurement.get("statistic") or "median")
    return {
        **row,
        "value": gates.summarize([1000.0 / ms for ms in scenario_runs], statistic),
        "status": "measured",
        "measurement_ids": [str(measurement["id"])],
        "derivation": {
            "kind": "throughput",
            "framework": label,
            "scenario": scenario,
            "scenario_runs_ms": scenario_runs,
            "statistic": statistic,
            "tokens_per_step": 1.0,
            "runs_ms": measurement["runs_ms"],
            "source_metric": measurement.get("metric"),
            "source_unit": measurement.get("unit"),
            "source_value": measurement["value"],
        },
    }


def _phased_comparison(state, snapshot, sources, phase, entries, extras, unavailable):
    measurements = {}
    for label, measurement, timing in entries:
        if timing is None:
            continue
        groups, meta = timing
        measurements[str(measurement["id"])] = {
            key: meta[key] for key in ("aggregation", "primary_scenario", "primary_runs_ms", "primary_phase")
        } | {
            "framework": label,
            "scenarios": {name: {"runs_ms": runs} for name, runs in groups if meta["phases"][name] == phase},
        }
    sota = state["measurements"].get("sota_e2e")
    extra_frameworks = {
        label: {
            "source_measurement_id": str(sota["id"]),
            "scenarios": {name: {"runs_ms": runs} for name, runs in timings[phase].items()},
        }
        for label, timings in extras.items()
    }
    scenarios = sorted({
        name for entry in (*measurements.values(), *extra_frameworks.values()) for name in entry["scenarios"]
    }, key=_embedded_number_key)
    frameworks = [
        (label, measurement, measurements.get(str(measurement["id"])) if timing is not None else None,
         "no verified timing recorded for this scenario")
        for label, measurement, timing in entries
    ] + [
        (label, sota, entry, "no verified timing recorded for this scenario")
        for label, entry in extra_frameworks.items()
    ] + [(label, None, None, reason) for label, _, reason in unavailable]
    breakdown = {
        "schema": SCENARIO_BREAKDOWN_SCHEMA,
        "phase": phase,
        "scenarios": scenarios,
        "measurements": measurements,
        "extra_frameworks": extra_frameworks,
    }
    payload = (json.dumps(breakdown, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path = sources.parent / "data" / f"comparison-{phase}-scenarios.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file() or path.read_bytes() != payload:
        path.write_bytes(payload)
    device = gates.policy_of(state).get("device") or {}
    document = _base(
        state, "backends", snapshot, sources, phase=phase,
        title=f"{phase.title()} backend comparison",
        cohort=f"{state.get('task')}: {device.get('model', '?')}",
        metric=PREFILL_THROUGHPUT_METRIC if phase == "prefill" else THROUGHPUT_METRIC,
        unit=THROUGHPUT_UNIT,
        x_axis="scenario",
        uncertainty_method="Each bar summarizes the per-run throughput for one scenario",
        scenarios=scenarios,
        frameworks=[label for label, *_ in frameworks],
        rows=[
            _phased_scenario_row(label, scenario, measurement, entry, missing)
            for scenario in scenarios
            for label, measurement, entry, missing in frameworks
        ],
    )
    document["provenance"].append({"path": f"../data/{path.name}", "sha256": _sha256(payload)})
    return document


def _comparisons(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    best, sota = (state["measurements"].get(key) for key in ("best", "sota_e2e"))
    best_timing = _job_scenario_timings(state, best, phased=True)
    sota_timing = _job_scenario_timings(state, sota, phased=True)
    if best_timing is None and sota_timing is None:
        legacy = _comparison(state, snapshot, sources)
        return {"comparison": legacy} if legacy is not None else {}

    sota_label = str((sota or {}).get("software") or "SOTA")
    if sota_label.casefold() == "flagmega":
        sota_label = "SOTA"
    entries = [("FlagMega", best, best_timing), (sota_label, sota, sota_timing)]
    labels = {label for label, _, _ in entries}
    extras = _external_scenario_stacks(sota, sota_timing[1], labels) if sota_timing is not None else {}
    labels.update(extras)
    unavailable = [row for row in _probed_unavailable_backends(state, sota) if row[0] not in labels]
    return {
        f"comparison-{phase}": _phased_comparison(state, snapshot, sources, phase, entries, extras, unavailable)
        for phase in PHASES
    }
