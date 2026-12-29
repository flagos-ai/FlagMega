# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate saved data against its publication or artifact contract."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.core import workspace as state_mod
from flagmega.optimize.core.errors import FigureError
from flagmega.optimize.publishing.figures.provenance import PHASES, SCENARIO_BREAKDOWN_SCHEMA
from flagmega.optimize.render import swimlane as swimlane_renderer
from flagmega.optimize.render import workspace as renderer
from flagmega.optimize.telemetry import profile as profile_mod


def _measurement_index(snapshot: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Every measurement id the frozen state holds, by id."""

    index: dict[str, Mapping[str, Any]] = {}
    measurements = snapshot.get("measurements") or {}
    for kind in ("baseline", "sota_e2e"):
        item = measurements.get(kind)
        if isinstance(item, Mapping):
            index[str(item.get("id"))] = item
    for item in measurements.get("candidates") or []:
        if isinstance(item, Mapping):
            index[str(item.get("id"))] = item
    records = dict(snapshot.get("kernel_archive") or {})
    records.update(snapshot.get("kernels") or {})
    for record in records.values():
        sota = record.get("sota")
        if isinstance(sota, Mapping):
            index[str(sota.get("id"))] = sota
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                index[str(item.get("id"))] = item
    return index


def _positive_runs(runs: Any, count: int) -> bool:
    return (
        isinstance(runs, list)
        and len(runs) == count
        and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in runs)
    )


def _same_runs(runs: Any, recorded: list[Any]) -> bool:
    return _positive_runs(runs, len(recorded)) and _positive_runs(recorded, len(recorded)) and all(
        gates.same_value(left, right) for left, right in zip(runs, recorded, strict=True)
    )


def _validate_scenario_runs(entry, scenarios, count, label, source, *, phased):
    per_scenario = entry.get("scenarios") if isinstance(entry, Mapping) else None
    required = set(scenarios)
    if (
        not isinstance(per_scenario, Mapping) or not per_scenario
        or not (set(per_scenario) <= required if phased else set(per_scenario) == required)
    ):
        raise FigureError(f"{source}: scenario breakdown for {label!r} must cover valid scenarios in {scenarios!r}")
    matrix = []
    for scenario in scenarios:
        if scenario not in per_scenario:
            continue
        cell = per_scenario[scenario]
        runs = cell.get("runs_ms") if isinstance(cell, Mapping) else None
        if not _positive_runs(runs, count):
            raise FigureError(f"{source}: scenario {scenario!r} for {label!r} needs {count} positive runs_ms")
        matrix.append([float(x) for x in runs])
    return matrix


def _validate_primary_scenario(entry, recorded, phase, measurement_id, source):
    from flagmega.optimize.publishing.figures.scenarios import _scenario_phase

    primary = entry.get("primary_scenario")
    per_scenario = entry["scenarios"]
    if not isinstance(primary, str) or not primary.strip():
        raise FigureError(f"{source}: primary_scenario_ms breakdown for {measurement_id!r} needs a primary_scenario")
    if not _same_runs(entry.get("primary_runs_ms"), recorded):
        raise FigureError(f"{source}: primary_runs_ms disagrees with measurement {measurement_id!r} runs_ms")
    if primary in per_scenario:
        if not _same_runs(per_scenario[primary]["runs_ms"], recorded):
            raise FigureError(f"{source}: primary scenario {primary!r} disagrees with measurement {measurement_id!r}")
        return
    primary_phase = entry.get("primary_phase", _scenario_phase(primary, {}))
    if phase not in PHASES or primary_phase not in PHASES or primary_phase == phase:
        raise FigureError(
            f"{source}: primary scenario {primary!r} is missing from the breakdown for {measurement_id!r}"
        )


def _validate_extra_frameworks(breakdown, index, source):
    extras = breakdown.get("extra_frameworks", {})
    if not isinstance(extras, Mapping):
        raise FigureError(f"{source}: extra_frameworks must be a mapping")
    entries = breakdown["measurements"]
    labels = {entry.get("framework") for entry in entries.values()}
    for label, entry in extras.items():
        if not isinstance(label, str) or not label.strip() or label in labels or not isinstance(entry, Mapping):
            raise FigureError(f"{source}: invalid extra framework {label!r}")
        measurement_id = entry.get("source_measurement_id")
        measurement = index.get(measurement_id)
        if measurement_id not in entries or not measurement or measurement.get("kind") != "sota_e2e":
            raise FigureError(f"{source}: extra framework {label!r} must cite the pinned SOTA measurement")
        _validate_scenario_runs(
            entry, breakdown["scenarios"], len(measurement["runs_ms"]), label, source, phased=True
        )


def _validate_scenario_breakdown(
    breakdown: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
    source: Path,
) -> None:
    scenarios = breakdown.get("scenarios")
    phase = breakdown.get("phase")
    minimum = 1 if phase in PHASES else 2
    if not isinstance(scenarios, list) or len(scenarios) < minimum or not all(
        isinstance(s, str) and s.strip() for s in scenarios
    ):
        raise FigureError(f"{source}: scenario breakdown needs at least {minimum} named scenario(s)")
    entries = breakdown.get("measurements")
    if not isinstance(entries, Mapping) or not entries:
        raise FigureError(f"{source}: scenario breakdown needs at least one measurement entry")
    for measurement_id, entry in entries.items():
        measurement = index.get(str(measurement_id))
        if measurement is None or measurement.get("status") != "verified" or measurement.get("numerics") == "fail":
            raise FigureError(f"{source}: scenario breakdown cites ineligible measurement {measurement_id!r}")
        recorded = measurement.get("runs_ms")
        if not isinstance(recorded, list) or not recorded:
            raise FigureError(f"{source}: scenario breakdown measurement {measurement_id!r} lacks runs_ms")
        matrix = _validate_scenario_runs(
            entry, scenarios, len(recorded), measurement_id, source, phased=phase in PHASES
        )
        aggregation = entry.get("aggregation", "round_mean_ms")
        if aggregation == "primary_scenario_ms":
            _validate_primary_scenario(entry, recorded, phase, measurement_id, source)
        elif aggregation == "primary_prompt_ttft_ms":
            _validate_prompt_ttft(entry, recorded, measurement_id, source)
        else:
            for round_idx, expected_mean in enumerate(recorded):
                actual_mean = sum(col[round_idx] for col in matrix) / len(matrix)
                if type(expected_mean) not in (int, float) or not gates.same_value(actual_mean, float(expected_mean)):
                    raise FigureError(
                        f"{source}: scenario breakdown round {round_idx + 1} mean ({actual_mean!r}) "
                        f"disagrees with measurement {measurement_id!r} runs_ms ({expected_mean!r})"
                    )
    if "extra_frameworks" in breakdown:
        _validate_extra_frameworks(breakdown, index, source)


def _validate_prompt_ttft(entry, recorded, measurement_id, source):
    primary = entry.get("primary_scenario")
    prompt_tokens = entry.get("prompt_tokens")
    per_scenario = entry["scenarios"]
    if (
        not isinstance(primary, str) or primary not in per_scenario
        or type(prompt_tokens) is not int or prompt_tokens <= 0
    ):
        raise FigureError(
            f"{source}: primary_prompt_ttft_ms breakdown for {measurement_id!r} needs valid primary_scenario "
            "and positive integer prompt_tokens"
        )
    for idx, (per_token, ttft) in enumerate(zip(per_scenario[primary]["runs_ms"], recorded, strict=True), start=1):
        actual = float(per_token) * prompt_tokens
        if type(ttft) not in (int, float) or not gates.same_value(actual, float(ttft)):
            raise FigureError(
                f"{source}: scenario breakdown round {idx} primary TTFT ({actual!r}) "
                f"disagrees with measurement {measurement_id!r} runs_ms ({ttft!r})"
            )


def _scenario_derivation_runs(source, row, derivation, measurement_id, breakdowns):
    if len(breakdowns) != 1:
        raise FigureError(f"{source}: scenario throughput needs exactly one pinned scenario breakdown")
    breakdown = breakdowns[0]
    scenario = derivation.get("scenario")
    if not isinstance(scenario, str) or scenario != row.get("scenario"):
        raise FigureError(
            f"{source}: derivation scenario {scenario!r} disagrees with row scenario {row.get('scenario')!r}"
        )
    entry = breakdown["measurements"].get(measurement_id, {})
    if breakdown.get("phase") in PHASES:
        label = row["label"]
        if derivation.get("framework") != label or derivation.get("tokens_per_step") != 1:
            raise FigureError(f"{source}: phased throughput must match the row's framework and use per-token timings")
        extra = breakdown.get("extra_frameworks", {}).get(label)
        if extra is not None and extra["source_measurement_id"] == measurement_id:
            entry = extra
        elif label != entry.get("framework"):
            raise FigureError(f"{source}: framework {label!r} does not match the pinned scenario breakdown")
    expected = entry.get("scenarios", {}).get(scenario, {}).get("runs_ms")
    if not isinstance(expected, list) or not _same_runs(derivation.get("scenario_runs_ms"), expected):
        raise FigureError(f"{source}: scenario_runs_ms for {scenario!r} disagrees with pinned breakdown")
    return expected


def _check_pinned_rows(data: Mapping[str, Any], source: Path) -> None:
    """Recompute figure values from their pinned measurements or operator profile."""

    from flagmega.optimize.publishing.figures.pins import _check_profile_rows

    indexes, profiles, breakdowns = _load_figure_evidence(data, source)
    if "phase" in data or any(breakdown.get("phase") in PHASES for breakdown in breakdowns):
        if (
            data["synthetic"] or len(indexes) != 1 or len(breakdowns) != 1 or data.get("phase") not in PHASES
            or data["phase"] != breakdowns[0].get("phase") or data.get("scenarios") != breakdowns[0].get("scenarios")
        ):
            raise FigureError(f"{source}: phased comparison needs one matching breakdown and one state snapshot")
        for row in data["rows"]:
            if row.get("value") is not None and (
                not isinstance(row.get("derivation"), Mapping) or "scenario" not in row["derivation"]
                or len(row["measurement_ids"]) != 1 or "low" in row or "high" in row
            ):
                raise FigureError(f"{source}: phased comparison bars need a scenario derivation and one measurement id")

    if profiles and data.get("chart_role") == "graph_operator_latency":
        if len(profiles) != 1 or len(indexes) != 1:
            raise FigureError(f"{source}: operator latency needs one profile and one state snapshot")
        _check_profile_rows(data, source, profiles[0], indexes[0])
        return

    _verify_pinned_baseline_rows(indexes, breakdowns, source, data)


def _load_figure_evidence(data, source):
    indexes, profiles, breakdowns = [], [], []
    for pin in data.get("provenance") or []:
        if not isinstance(pin, Mapping):
            continue
        path = (source.parent / str(pin.get("path") or "")).resolve()
        if not path.is_file():
            continue
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(document, Mapping):
            continue
        if document.get("schema") == state_mod.STATE_SCHEMA:
            indexes.append(_measurement_index(document))
        if document.get("schema") == profile_mod.PROFILE_SCHEMA:
            profiles.append(document)
        if document.get("schema") == SCENARIO_BREAKDOWN_SCHEMA:
            breakdowns.append(document)
    return indexes, profiles, breakdowns


def _verify_pinned_baseline_rows(indexes, breakdowns, source, data):
    from flagmega.optimize.publishing.figures.pins import _check_derivation

    for index in indexes:
        for breakdown in breakdowns:
            _validate_scenario_breakdown(breakdown, index, source)
        for row in data.get("rows") or []:
            if not isinstance(row, Mapping):
                continue
            for measurement_id in row.get("measurement_ids") or []:
                measurement = index.get(str(measurement_id))
                if measurement is None:
                    raise FigureError(
                        f"{source}: row names measurement {measurement_id!r}, "
                        "which the pinned state does not hold"
                    )
                if measurement.get("status") != "verified" or measurement.get("numerics") == "fail":
                    raise FigureError(f"{source}: measurement {measurement_id!r} is not eligible for a figure")
                if row.get("derivation") is not None:
                    _check_derivation(
                        source, row, measurement, row["derivation"], str(measurement_id), breakdowns=breakdowns
                    )
                    continue
                value = row.get("value")
                if value is not None:
                    recorded = measurement.get("value")
                    if not isinstance(recorded, (int, float)) or not gates.same_value(value, recorded):
                        raise FigureError(
                            f"{source}: row value {value!r} differs from measurement "
                            f"{measurement_id!r} ({recorded!r})"
                        )


def _validated_svg(source: Path) -> str:
    """Validate one collected source with the renderer its data requires."""

    from flagmega.optimize.publishing.figures.pins import _check_swimlane_pins

    try:
        data = json.loads(source.read_text(encoding="utf-8"))
        if "panels" in data and "template_binding" not in data:
            swimlane_renderer.validate(data)
            _check_swimlane_pins(data, source)
            return swimlane_renderer.render(data)
        renderer.validate(data, source)
        _check_pinned_rows(data, source)
        return renderer.render(data)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise FigureError(f"{source}: {error}") from error


def validate_source(source: str | Path) -> None:
    """Check a collected source the way ``render_source`` will read it."""

    _validated_svg(Path(source))
