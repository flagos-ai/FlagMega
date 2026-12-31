# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify pinned figure inputs and derivations."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.core.errors import FigureError, StateError
from flagmega.optimize.publishing.figures.provenance import _sha256
from flagmega.optimize.publishing.figures.verify import _scenario_derivation_runs
from flagmega.optimize.telemetry import profile as profile_mod
from flagmega.optimize.telemetry import trace as kernel_trace_mod


def _check_derivation(
    source: Path,
    row: Mapping[str, Any],
    measurement: Mapping[str, Any],
    derivation: Any,
    measurement_id: str,
    *,
    breakdowns: Sequence[Mapping[str, Any]] = (),
) -> None:
    """A derived row must recompute from the pinned measurement's own times."""

    if not isinstance(derivation, Mapping) or derivation.get("kind") != "throughput":
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} must convert "
            f"to throughput, not {derivation!r}"
        )
    tokens = derivation.get("tokens_per_step")
    if type(tokens) not in (int, float) or not math.isfinite(tokens) or tokens <= 0:
        raise FigureError(
            f"{source}: measurement {measurement_id!r} needs a positive tokens_per_step, got {tokens!r}"
        )
    statistic = str(derivation.get("statistic") or "median")
    if statistic not in gates.STATISTICS:
        raise FigureError(f"{source}: measurement {measurement_id!r} uses the unknown statistic {statistic!r}")
    if statistic != str(measurement.get("statistic") or "median"):
        raise FigureError(
            f"{source}: measurement {measurement_id!r} was summarized by {measurement.get('statistic')!r}, "
            f"not {statistic!r}"
        )
    recorded = measurement.get("runs_ms")
    if not isinstance(recorded, list) or not recorded:
        raise FigureError(
            f"{source}: measurement {measurement_id!r} has no per-run times; throughput cannot be reproduced"
        )
    copied = derivation.get("runs_ms")
    if not isinstance(copied, list) or len(copied) != len(recorded):
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} must copy its per-run times"
        )
    for index, (left, right) in enumerate(zip(copied, recorded, strict=True), start=1):
        if (
            type(left) not in (int, float)
            or type(right) not in (int, float)
            or not gates.same_value(left, right)
        ):
            raise FigureError(
                f"{source}: derivation runs_ms[{index}] disagrees with measurement {measurement_id!r}"
            )
    metric = measurement.get("metric")
    unit = measurement.get("unit")
    value = measurement.get("value")
    source_value = derivation.get("source_value")
    if (
        str(derivation.get("source_metric")) != str(metric)
        or str(derivation.get("source_unit")) != str(unit)
        or type(source_value) not in (int, float)
        or type(value) not in (int, float)
        or not gates.same_value(source_value, value)
    ):
        raise FigureError(
            f"{source}: the derivation for measurement {measurement_id!r} "
            f"({derivation.get('source_metric')!r} {source_value!r} {derivation.get('source_unit')!r}) "
            f"disagrees with the pinned measurement ({metric!r} {value!r} {unit!r})"
        )
    active_timings = recorded
    if "scenario" in derivation or "scenario_runs_ms" in derivation:
        active_timings = _scenario_derivation_runs(source, row, derivation, measurement_id, breakdowns)
    rates = [float(tokens) * 1000.0 / float(timing) for timing in active_timings]
    derived = gates.summarize(rates, statistic)
    plotted = row.get("value")
    if type(plotted) not in (int, float) or not gates.same_value(plotted, derived):
        raise FigureError(
            f"{source}: row value {plotted!r} differs from the derived throughput for "
            f"measurement {measurement_id!r} ({derived!r})"
        )


def _check_profile_rows(
    data: Mapping[str, Any], source: Path, raw_profile: Mapping[str, Any],
    index: Mapping[str, Mapping[str, Any]],
) -> None:
    try:
        profile = profile_mod.normalize_profile(raw_profile)
    except StateError as error:
        raise FigureError(f"{source}: {error}") from error

    ids = data.get("measurement_ids")
    if not isinstance(ids, list) or len(ids) != 1 or not isinstance(ids[0], str):
        raise FigureError(f"{source}: operator latency needs one measurement ID")
    measurement = index.get(ids[0], {})
    if (measurement.get("status") != "verified" or measurement.get("numerics") == "fail"
            or measurement.get("artifact_sha256") != profile["artifact"]["sha256"]):
        raise FigureError(f"{source}: the pinned measurement must verify the profiled artifact")
    if data["unit"] != "ms":
        raise FigureError(f"{source}: per-step operator device time must use ms")

    expected = {op["name"]: op["device_ms"] / profile["steps"] for op in profile["operators"]}
    rows = {row.get("operator", row["label"]): row for row in data["rows"]}
    if len(data["rows"]) != len(expected) or rows.keys() != expected.keys():
        raise FigureError(f"{source}: plot each operator in the pinned profile exactly once")
    for operator, row in rows.items():
        value = row["value"]
        if row.get("measurement_ids") != ids or value is None or not gates.same_value(value, expected[operator]):
            raise FigureError(f"{source}: row for {operator!r} differs from the pinned operator profile")


def _check_swimlane_pins(data: Mapping[str, Any], source: Path) -> None:
    """A swimlane may only draw the panels of the kernel trace it pins.

    The pinned file is the recorded evidence; the source is a derived view of
    it.  So exactly one pinned document must be a kernel trace, and the drawn
    panels and window must equal the pinned document's, byte for byte.
    """

    evidence: list[Mapping[str, Any]] = []
    for pin in data.get("provenance") or []:
        if not isinstance(pin, Mapping):
            continue
        path = (source.parent / str(pin.get("path") or "")).resolve()
        if not path.is_file():
            raise FigureError(f"{source}: the pinned evidence file {pin.get('path')} is missing")
        payload = path.read_bytes()
        if _sha256(payload) != pin.get("sha256"):
            raise FigureError(f"{source}: the pinned evidence file {pin.get('path')} changed")
        try:
            document = json.loads(payload)
        except (ValueError, UnicodeDecodeError) as error:
            raise FigureError(f"{source}: {pin.get('path')} is not JSON: {error}") from error
        if isinstance(document, Mapping) and document.get("schema") == kernel_trace_mod.KERNEL_TRACE_SCHEMA:
            evidence.append(document)
    if len(evidence) != 1:
        raise FigureError(
            f"{source}: a swimlane source pins exactly one kernel trace; found {len(evidence)}"
        )
    document = evidence[0]
    if data.get("panels") != document.get("panels") or data.get("window_ns") != document.get("window_ns"):
        raise FigureError(
            f"{source}: the swimlane differs from the pinned kernel trace; collect the figure again"
        )
