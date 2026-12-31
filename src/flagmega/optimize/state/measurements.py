# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate timing evidence and apply measurement events."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any, cast

from flagmega.optimize import gates
from flagmega.optimize.core import clock
from flagmega.optimize.state.schema import (
    _MEASUREMENT_KEYS,
    _SHA256,
    MEASUREMENT_KINDS,
    MEASUREMENT_STATUSES,
    _identifier,
    _mapping,
    _nonempty,
    _number,
    _require,
    _require_loop,
)
from flagmega.optimize.state.timing_receipts import _job_evidence, _verify_measurement_job_evidence


def _measurement_ids(state: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    measurements = state.get("measurements") or {}
    for kind in ("baseline", "sota_e2e"):
        item = measurements.get(kind)
        if isinstance(item, Mapping):
            ids.add(str(item.get("id")))
    for item in measurements.get("candidates") or []:
        ids.add(str(item.get("id")))
    records = [
        *(state.get("kernels") or {}).values(),
        *(state.get("kernel_archive") or {}).values(),
    ]
    for record in records:
        if isinstance(record.get("sota"), Mapping):
            ids.add(str(record["sota"].get("id")))
        for item in record.get("results") or []:
            ids.add(str(item.get("id")))
    return ids


def _measurement_records(state: Mapping[str, Any]):
    """Every measurement the state holds, including the derived ``best`` copies."""

    measurements = state.get("measurements") or {}
    for key in ("baseline", "sota_e2e", "best", "top"):
        item = measurements.get(key)
        if isinstance(item, Mapping):
            yield item
    for item in measurements.get("candidates") or []:
        if isinstance(item, Mapping):
            yield item
    for record in [
        *(state.get("kernels") or {}).values(),
        *((state.get("kernel_archive") or {}).values()),
    ]:
        if not isinstance(record, Mapping):
            continue
        if isinstance(record.get("sota"), Mapping):
            yield record["sota"]
        for item in record.get("results") or []:
            if isinstance(item, Mapping):
                yield item


def attach_timing_evidence(state: dict[str, Any]) -> dict[str, Any]:
    """Attach the job's raw timings to every verified measurement that lacks them.

    A measurement recorded before the state kept per-run times still cites the
    job that produced it; the collector re-reads that job's ``runs.json`` once
    and pins the values in the figure snapshot, so a throughput figure never
    depends on a number typed in after the fact.
    """

    for measurement in _measurement_records(state):
        if measurement.get("status") != "verified" or "runs_ms" in measurement:
            continue
        if not str(measurement.get("job") or "").strip():
            continue
        kind = measurement.get("kind")
        loop_id = measurement.get("loop") if kind in ("candidate", "kernel_result", "sota_per_op") else None
        timings = _job_evidence(state, measurement, loop_id)
        if timings is not None:
            cast(MutableMapping[str, Any], measurement)["runs_ms"] = timings
    return state


def normalize_measurement(
    state: Mapping[str, Any],
    raw: Any,
    now: str | None = None,
) -> dict[str, Any]:
    """Validate one measurement and return the subset the workflow keeps.

    The comparison ``value`` is always the declared ``statistic`` (median by
    default) of the recorded ``runs``; a supplied value must agree with it.
    """

    at = now or clock.utcnow()
    document = _mapping(raw, "measurement")
    unknown = sorted(set(document) - _MEASUREMENT_KEYS)
    _require(not unknown, f"measurement has unknown key(s): {', '.join(unknown)}")

    measurement: dict[str, Any] = {
        "id": _identifier(document.get("id"), "measurement.id"),
        "kind": _nonempty(document.get("kind"), "measurement.kind"),
        "metric": _nonempty(document.get("metric"), "measurement.metric"),
        "unit": _nonempty(document.get("unit"), "measurement.unit"),
        "boundary": _nonempty(document.get("boundary"), "measurement.boundary"),
        "hardware": _nonempty(document.get("hardware"), "measurement.hardware"),
        "status": _nonempty(document.get("status"), "measurement.status"),
        "at": str(document.get("at") or at),
    }
    kind = measurement["kind"]
    _require(kind in MEASUREMENT_KINDS, f"measurement.kind must be one of {', '.join(MEASUREMENT_KINDS)}")
    _require(
        measurement["status"] in MEASUREMENT_STATUSES,
        f"measurement.status must be one of {', '.join(MEASUREMENT_STATUSES)}",
    )

    runs = document.get("runs")
    _require(isinstance(runs, list) and bool(runs), "measurement.runs must be a non-empty list of timing runs")
    measurement["runs"] = [_number(item, "measurement.runs[]") for item in cast(list, runs)]
    statistic = str(document.get("statistic") or "median")
    _require(statistic in gates.STATISTICS, f"measurement.statistic must be one of {', '.join(gates.STATISTICS)}")
    measurement["statistic"] = statistic
    derived = gates.summarize(measurement["runs"], statistic)
    if "value" in document:
        value = _number(document.get("value"), "measurement.value")
        _require(
            gates.same_value(value, derived),
            f"measurement.value {value:g} is not the {statistic} of its runs ({derived:g})",
        )
    measurement["value"] = derived
    if "runs_ms" in document:
        timings = document["runs_ms"]
        _require(isinstance(timings, list), "measurement.runs_ms must be a list of per-run times in ms")
        _require(
            len(timings) == len(measurement["runs"]),
            "measurement.runs_ms must list one timing per run",
        )
        measurement["runs_ms"] = [_number(item, "measurement.runs_ms[]") for item in timings]
        _require(all(item > 0 for item in measurement["runs_ms"]), "measurement.runs_ms must be positive")
    if measurement["status"] == "verified":
        _require(
            len(measurement["runs"]) >= gates.MIN_RUNS,
            f"a verified measurement needs at least {gates.MIN_RUNS} runs",
        )

    policy = gates.policy_of(state)
    if "direction" in document:
        _require(document["direction"] in ("higher", "lower"), "measurement.direction must be higher or lower")
        measurement["direction"] = document["direction"]

    if kind in gates.E2E_KINDS:
        _require(
            measurement["metric"] == policy["metric"],
            f"measurement.metric {measurement['metric']!r} does not match the task metric {policy['metric']!r}",
        )
        _require(
            measurement["unit"] == policy["unit"],
            f"measurement.unit {measurement['unit']!r} does not match the task unit {policy['unit']!r}",
        )
        _require(
            measurement["boundary"] == policy["boundary"],
            f"measurement.boundary {measurement['boundary']!r} does not match the task boundary "
            f"{policy['boundary']!r}",
        )
        _require(
            measurement.get("direction", policy["direction"]) == policy["direction"],
            f"measurement.direction must match the task direction {policy['direction']!r}",
        )
        measurement["direction"] = policy["direction"]
    else:
        _require(
            "direction" in measurement,
            "a per-operator measurement must state its direction (lower for latency)",
        )

    if kind in ("candidate", "kernel_result"):
        numerics = document.get("numerics")
        _require(numerics in ("pass", "fail"), "candidate and kernel measurements must set numerics to pass or fail")
        measurement["numerics"] = numerics
    elif "numerics" in document:
        _require(document["numerics"] in ("pass", "fail"), "measurement.numerics must be pass or fail")
        measurement["numerics"] = document["numerics"]

    if kind in gates.KERNEL_KINDS:
        measurement["kernel"] = _identifier(document.get("kernel"), "measurement.kernel")
    elif "kernel" in document:
        measurement["kernel"] = _identifier(document["kernel"], "measurement.kernel")

    for key in ("software", "precision", "workload", "note", "candidate_id", "job", "verified_by"):
        if key in document:
            measurement[key] = _nonempty(document[key], f"measurement.{key}")
    if "runs_document" in document:
        _require("job" in measurement, "measurement.runs_document requires a cited job (`--job`)")
        measurement["runs_document"] = _nonempty(document["runs_document"], "measurement.runs_document")
    if "verified_at" in document:
        measurement["verified_at"] = _nonempty(document["verified_at"], "measurement.verified_at")
    if "artifact_sha256" in document:
        digest = _nonempty(document["artifact_sha256"], "measurement.artifact_sha256")
        _require(bool(_SHA256.match(digest)), "measurement.artifact_sha256 must be a sha256 hex digest")
        measurement["artifact_sha256"] = digest

    if measurement["status"] == "disputed":
        _require("note" in measurement, "a disputed measurement needs a note explaining the dispute")
    _verify_measurement_job_evidence(measurement, kind, state)
    return measurement


def _beats(direction: str, candidate: Mapping[str, Any], current: Mapping[str, Any] | None) -> bool:
    if current is None:
        return True
    if direction == "higher":
        return float(candidate["value"]) > float(current["value"])
    return float(candidate["value"]) < float(current["value"])


def _shippable(state: Mapping[str, Any], measurement: Mapping[str, Any]) -> bool:
    return gates.promotable(measurement) and gates.artifact_verified(gates.artifact_for(state, measurement))


def _recompute_best(state: dict[str, Any]) -> None:
    """``best`` moves only on a gain above the noise; ``top`` is the raw maximum."""

    policy = gates.policy_of(state)
    best: Mapping[str, Any] | None = None
    top: Mapping[str, Any] | None = None
    for measurement in state["measurements"]["candidates"]:
        if not _shippable(state, measurement):
            continue
        if _beats(policy["direction"], measurement, top):
            top = measurement
        if best is None or gates.gain_ok(policy["direction"], best["value"], measurement["value"], policy["noise_pct"]):
            best = measurement
    state["measurements"]["best"] = dict(best) if best is not None else None
    state["measurements"]["top"] = dict(top) if top is not None else None


def _recompute_kernel(state: dict[str, Any], kernel_id: str) -> None:
    """Re-derive a kernel's best from every eligible result, then its status."""

    policy = gates.policy_of(state)
    record = (state.get("kernels") or {}).get(kernel_id)
    if record is None:
        record = (state.get("kernel_archive") or {})[kernel_id]
    sota = record.get("sota")
    best: Mapping[str, Any] | None = None
    for result in record.get("results") or []:
        if not gates.promotable(result) or not gates.hardware_ok(result, policy):
            continue
        if isinstance(sota, Mapping) and gates.comparison_mismatch(result, sota) is not None:
            continue
        if _beats(str(result.get("direction")), result, best):
            best = result
    if best is None:
        # Keep the most recent result visible so the gate can explain why it
        # does not count (unit or boundary mismatch, failed numerics, ...).
        best = next(
            (item for item in reversed(record.get("results") or []) if gates.promotable(item)),
            None,
        )
    record["best"] = dict(best) if best is not None else None
    results = record.get("results") or []
    record["latest"] = dict(results[-1]) if results else None
    record["status"] = gates.kernel_row(state, kernel_id, record)["status"]


def _record_measurement(state: dict[str, Any], event: Mapping[str, Any], now: str) -> None:
    measurement = normalize_measurement(state, event.get("measurement"), now)
    kind = measurement["kind"]
    phase = state.get("phase")
    _require(
        measurement["id"] not in _measurement_ids(state),
        f"measurement {measurement['id']!r} is already recorded; use `opt verify-measurement` to change it",
    )

    if kind == "baseline":
        _require(phase == "BASELINE", "the baseline is recorded before stage 1 starts")
        state["measurements"]["baseline"] = measurement
        return
    if kind == "sota_e2e":
        _require(phase in ("BASELINE", "S1"), "the SOTA e2e reference is recorded before stage 2")
        state["measurements"]["sota_e2e"] = measurement
        return

    if kind == "candidate":
        loop = _require_loop(state)
        _require(
            state.get("stage") == "VERIFY_MEASURE",
            "end-to-end candidates are measured at the VERIFY_MEASURE stage, against this loop's artifact",
        )
        artifact = gates.loop_artifact(state, loop["id"])
        _require(gates.artifact_verified(artifact), "this loop has no verified artifact to measure")
        digest = cast(Mapping[str, Any], artifact)["artifact_sha256"]
        _require(
            measurement.get("artifact_sha256", digest) == digest,
            "the candidate names a different artifact than the one verified for this loop",
        )
        measurement["artifact_sha256"] = digest
        measurement["loop"] = loop["id"]
        state["measurements"]["candidates"].append(measurement)
        cast(MutableMapping[str, Any], loop)["candidates"].append(measurement["id"])
        _recompute_best(state)
        return

    kernel_id = measurement["kernel"]
    _require(kernel_id in state["kernels"], f"kernel {kernel_id!r} is not part of the current plan")
    record = state["kernels"][kernel_id]

    if kind == "sota_per_op":
        _require(
            state.get("stage") in ("GRAPH_PLAN", "KERNEL_LOOPS"),
            "a per-operator SOTA is pinned during GRAPH_PLAN or KERNEL_LOOPS",
        )
        _require(record.get("sota") is None, f"kernel {kernel_id!r} already has a SOTA measurement")
        _require(not record.get("no_sota"), f"kernel {kernel_id!r} is planned as no_sota; replan to pin a SOTA")
        _require(measurement["status"] != "provisional", "a pinned SOTA must be verified")
        record["sota"] = measurement
        _recompute_kernel(state, kernel_id)
        return

    _require(state.get("stage") == "KERNEL_LOOPS", "kernel results are recorded during KERNEL_LOOPS")
    loop = _require_loop(state)
    _require(
        record.get("attempts_loop") == loop["id"] and int(record.get("attempts", 0)) > 0,
        f"start an attempt for kernel {kernel_id!r} first: `flagmega opt loop attempt --kernel {kernel_id}`",
    )
    measurement["loop"] = loop["id"]
    measurement["attempt"] = int(record["attempts"])
    record.setdefault("results", []).append(measurement)
    _recompute_kernel(state, kernel_id)
