# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Schemas and validation for optimization state or profiling evidence."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

from flagmega.optimize.core.errors import StateError

PROFILE_SCHEMA = "flagmega.profile/v1"


PROFILE_FILENAME = "profile.json"


TRACE_FILENAME = "trace.json"


MIN_STEPS = 2


MAX_OVERHEAD_PCT = 200.0


DEFAULT_STEPS = 20


DEFAULT_WARMUP = 5


DEFAULT_TOP = 20


DEFAULT_THRESHOLD_PCT = 90.0


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


_TOP_KEYS = {
    "schema",
    "created_at",
    "artifact",
    "device",
    "environment",
    "command",
    "job",
    "inputs",
    "steps",
    "warmup",
    "top",
    "threshold",
    "control",
    "operators",
    "total_device_ms",
    "hotspots",
    "summary",
    "trace",
    "ttgir",
    "graph",
}


_ARTIFACT_KEYS = {"path", "sha256"}


_DEVICE_KEYS = {"model", "uuid", "driver", "torch", "cuda", "npu", "cann", "triton", "capability"}


_JOB_KEYS = {"id", "dir", "label"}


_CONTROL_KEYS = {"unprofiled", "profiled", "overhead_pct"}


_RUNS_KEYS = {"runs", "median_ms", "steps"}


_OPERATOR_KEYS = {"name", "calls", "device_ms", "percent"}


_GRAPH_KEYS = {"path", "sha256", "step", "steps", "launches", "window_ns", "clock"}


_GRAPH_CLOCK_KEYS = {"source", "resolution_ns"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise StateError(message)


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be an object")
    return value


def _nonempty(value: Any, name: str) -> str:
    _require(isinstance(value, str), f"{name} must be a string")
    text = value.strip()
    _require(bool(text), f"{name} must not be empty")
    return text


def _integer(value: Any, name: str) -> int:
    _require(type(value) is int, f"{name} must be an integer")
    return value


def _number(value: Any, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be a number")
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    return number


def _strings(value: Any, name: str) -> list[str]:
    _require(isinstance(value, list) and bool(value), f"{name} must be a non-empty list of strings")
    return [_nonempty(item, f"{name}[{index}]") for index, item in enumerate(value)]


def _unknown(document: Mapping[str, Any], allowed: set[str], name: str) -> None:
    extra = sorted(set(document) - allowed)
    _require(not extra, f"{name} has unknown field(s): {', '.join(extra)}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def derive_hotspots(
    operators: Sequence[Mapping[str, Any]],
    *,
    top: int = DEFAULT_TOP,
    threshold: float = DEFAULT_THRESHOLD_PCT,
) -> list[str]:
    """The operators worth planning, from device time alone.

    Walk the descending table until ``threshold`` percent of device time is
    covered or ``top`` rows have been taken.  A tie breaks by name so two
    captures of the same workload name the same list.
    """

    _require(top >= 1, "profile.top must be at least 1")
    _require(0 < threshold <= 100, "profile.threshold must be in (0, 100]")
    total = sum(float(operator.get("device_ms", 0.0)) for operator in operators)
    if total <= 0:
        return []
    ordered = sorted(operators, key=lambda operator: (-float(operator["device_ms"]), str(operator["name"])))
    chosen: list[str] = []
    covered = 0.0
    for operator in ordered:
        chosen.append(str(operator["name"]))
        covered += float(operator["device_ms"])
        if covered / total * 100 >= threshold or len(chosen) >= top:
            break
    return chosen


def _summarize(
    operators: Sequence[Mapping[str, Any]],
    hotspots: Sequence[str],
    total: float,
) -> str:
    top = operators[0]
    selected = set(hotspots)
    covered = sum(float(operator["device_ms"]) for operator in operators if operator["name"] in selected)
    coverage = covered / total * 100
    return (
        f"{total:.3f} ms of device time across {len(operators)} operator(s); "
        f"{len(hotspots)} hotspot(s) cover {coverage:.1f}%; "
        f"top: {top['name']} ({top['percent']:.1f}%)"
    )


def normalize_profile(document: Any) -> dict[str, Any]:
    """Validate a ``flagmega.profile/v1`` document and derive its table.

    Derived fields (percentages, medians, overhead, hotspots, and the summary)
    are recomputed from the raw samples and the operator rows.  A stored value
    that disagrees with the derivation is ignored, so an agent-authored list
    can never become the plan's hotspot list.
    """

    document = _mapping(document, "profile")
    _unknown(document, _TOP_KEYS, "profile")
    _require(
        document.get("schema") == PROFILE_SCHEMA,
        f"profile.schema must be {PROFILE_SCHEMA!r}",
    )

    created_at = document.get("created_at")
    created_at = _now() if created_at is None else _nonempty(created_at, "profile.created_at")

    artifact = _mapping(document.get("artifact"), "profile.artifact")
    _unknown(artifact, _ARTIFACT_KEYS, "profile.artifact")
    artifact_path = _nonempty(artifact.get("path"), "profile.artifact.path")
    _require(
        Path(artifact_path).is_absolute(),
        "profile.artifact.path must be an absolute path so the artifact can be re-hashed",
    )
    digest = _nonempty(artifact.get("sha256"), "profile.artifact.sha256")
    _require(bool(_SHA256.match(digest)), "profile.artifact.sha256 must be a sha256 hex digest")

    device = _mapping(document.get("device"), "profile.device")
    _unknown(device, _DEVICE_KEYS, "profile.device")
    canonical_device = {"model": _nonempty(device.get("model"), "profile.device.model")}
    for key in sorted(_DEVICE_KEYS - {"model"}):
        if key in device:
            canonical_device[key] = _nonempty(device[key], f"profile.device.{key}")

    command = _strings(document.get("command"), "profile.command")

    job = _mapping(document.get("job"), "profile.job")
    _unknown(job, _JOB_KEYS, "profile.job")
    canonical_job = {"id": _nonempty(job.get("id"), "profile.job.id")}
    for key in ("dir", "label"):
        if key in job:
            canonical_job[key] = _nonempty(job[key], f"profile.job.{key}")

    inputs: list[str] | None = None
    if document.get("inputs") is not None:
        inputs = _strings(document.get("inputs"), "profile.inputs")

    steps = _integer(document.get("steps"), "profile.steps")
    _require(
        steps >= MIN_STEPS,
        f"profile.steps must be at least {MIN_STEPS}; one sample cannot separate signal from noise",
    )
    warmup = _integer(document.get("warmup", 0), "profile.warmup")
    _require(warmup >= 0, "profile.warmup must not be negative")
    top = _integer(document.get("top", DEFAULT_TOP), "profile.top")
    _require(top >= 1, "profile.top must be at least 1")
    threshold = _number(document.get("threshold", DEFAULT_THRESHOLD_PCT), "profile.threshold")
    _require(0 < threshold <= 100, "profile.threshold must be in (0, 100]")

    control = _mapping(document.get("control"), "profile.control")
    _unknown(control, _CONTROL_KEYS, "profile.control")
    unprofiled = _runs(control.get("unprofiled"), "profile.control.unprofiled", steps)
    profiled = _runs(control.get("profiled"), "profile.control.profiled", steps)
    overhead_pct = (profiled["median_ms"] / unprofiled["median_ms"] - 1.0) * 100.0
    _require(
        math.isfinite(overhead_pct),
        "profile.control overhead is not finite; the control runs are unusable",
    )

    raw_operators = document.get("operators")
    _require(
        isinstance(raw_operators, list) and bool(raw_operators),
        "profile.operators must be a non-empty list from the profiler",
    )
    operators: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_operators):
        row = _mapping(raw, f"profile.operators[{index}]")
        _unknown(row, _OPERATOR_KEYS, f"profile.operators[{index}]")
        name = _nonempty(row.get("name"), f"profile.operators[{index}].name")
        _require(name not in seen, f"profile.operators has a duplicate operator {name!r}")
        seen.add(name)
        calls = _integer(row.get("calls"), f"profile.operators[{index}].calls")
        _require(calls >= 1, f"profile.operators[{index}].calls must be at least 1")
        device_ms = _number(row.get("device_ms"), f"profile.operators[{index}].device_ms")
        _require(device_ms >= 0, f"profile.operators[{index}].device_ms must not be negative")
        operators.append({"name": name, "calls": calls, "device_ms": device_ms})
    total = sum(row["device_ms"] for row in operators)
    _require(total > 0, "profile.operators sum to zero device time; the profiler saw no work")
    operators.sort(key=lambda row: (-row["device_ms"], row["name"]))
    for row in operators:
        row["percent"] = round(row["device_ms"] / total * 100.0, 6)
    hotspots = derive_hotspots(operators, top=top, threshold=threshold)
    summary = _summarize(operators, hotspots, total)

    canonical: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "created_at": created_at,
        "artifact": {"path": artifact_path, "sha256": digest},
        "device": canonical_device,
        "command": command,
        "job": canonical_job,
        "steps": steps,
        "warmup": warmup,
        "top": top,
        "threshold": threshold,
        "control": {
            "unprofiled": unprofiled,
            "profiled": profiled,
            "overhead_pct": overhead_pct,
        },
        "operators": operators,
        "total_device_ms": total,
        "hotspots": hotspots,
        "summary": summary,
    }
    if inputs is not None:
        canonical["inputs"] = inputs
    if "environment" in document:
        canonical["environment"] = dict(_mapping(document["environment"], "profile.environment"))
    if document.get("trace") is not None:
        canonical["trace"] = _nonempty(document.get("trace"), "profile.trace")
    if document.get("ttgir") is not None:
        ttgir = document["ttgir"]
        if not isinstance(ttgir, dict):
            raise StateError("profile.ttgir must be an object")
        canonical["ttgir"] = ttgir
    if document.get("graph") is not None:
        canonical["graph"] = _graph_pin(document["graph"])
    return canonical


def _graph_pin(value: Any) -> dict[str, Any]:
    """The pinned device timeline a capture records beside the profile.

    The section is a pin, not the trace: the launches live in the hashed file,
    so the profile stays small and the evidence cannot be edited in place.
    """

    document = _mapping(value, "profile.graph")
    _unknown(document, _GRAPH_KEYS, "profile.graph")
    path = _nonempty(document.get("path"), "profile.graph.path")
    _require(Path(path).is_absolute(), "profile.graph.path must be an absolute path")
    digest = _nonempty(document.get("sha256"), "profile.graph.sha256")
    _require(bool(_SHA256.match(digest)), "profile.graph.sha256 must be a sha256 hex digest")
    step = _integer(document.get("step"), "profile.graph.step")
    steps = _integer(document.get("steps"), "profile.graph.steps")
    _require(1 <= step <= steps, "profile.graph.step must be within 1..steps")
    launches = _integer(document.get("launches"), "profile.graph.launches")
    _require(launches >= 1, "profile.graph.launches must be at least 1; a trace needs program work")
    window = document.get("window_ns")
    _require(
        isinstance(window, list) and len(window) == 2
        and all(type(item) is int for item in window) and 0 <= window[0] < window[1],
        "profile.graph.window_ns must be two increasing integer timestamps",
    )
    clock = _mapping(document.get("clock"), "profile.graph.clock")
    _unknown(clock, _GRAPH_CLOCK_KEYS, "profile.graph.clock")
    source = _nonempty(clock.get("source"), "profile.graph.clock.source")
    resolution = _integer(clock.get("resolution_ns"), "profile.graph.clock.resolution_ns")
    _require(resolution > 0, "profile.graph.clock.resolution_ns must be positive")
    return {
        "path": path,
        "sha256": digest,
        "step": step,
        "steps": steps,
        "launches": launches,
        "window_ns": list(window),
        "clock": {"source": source, "resolution_ns": resolution},
    }


def verify_graph_trace(
    pin: Mapping[str, Any],
    *,
    job_directory: Path,
    artifact: Mapping[str, Any],
) -> dict[str, Any]:
    """Read a pinned ``graph-trace.json`` and refuse one that is not this build's.

    The pin is recorded by ``capture`` and hashed; a file edited after capture,
    written outside the job, or recorded from another artifact cannot stand in
    for the evidence the graph plan reasons about.
    """

    from flagmega.runtime.profiling.graph_trace import normalize_trace

    path = Path(str(pin["path"]))
    _require(path.is_absolute(), "profile.graph.path must be absolute")
    _require(
        path.resolve().is_relative_to(job_directory.resolve()),
        f"{path}: the graph trace must be written inside the job directory {job_directory}",
    )
    _require(path.is_file(), f"{path}: the pinned graph trace is missing")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    _require(
        actual == pin["sha256"],
        f"{path}: its sha256 is {actual[:12]}, not {str(pin['sha256'])[:12]}; "
        "the graph trace changed since capture",
    )
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise StateError(f"{path}: the pinned graph trace is not JSON: {error}") from error
    document = normalize_trace(document, error_cls=StateError)
    recorded = document["artifact"]
    _require(
        Path(str(recorded["path"])).resolve() == Path(str(artifact["path"])).resolve()
        and recorded["sha256"] == artifact["sha256"],
        f"{path}: the graph trace recorded a different artifact "
        f"({str(recorded['sha256'])[:12]}) than the profile ({str(artifact['sha256'])[:12]}); "
        "capture writes both from the same build",
    )
    _require(
        document["clock"]["source"] == pin["clock"]["source"]
        and document["clock"]["resolution_ns"] == pin["clock"]["resolution_ns"],
        f"{path}: its clock disagrees with the profile's recorded clock",
    )
    _require(
        document["window_ns"] == pin["window_ns"]
        and len(document["launches"]) == pin["launches"],
        f"{path}: its window or launch count disagrees with the profile",
    )
    return document


def _runs(value: Any, name: str, steps: int) -> dict[str, Any]:
    document = _mapping(value, name)
    _unknown(document, _RUNS_KEYS, name)
    runs = document.get("runs")
    if not isinstance(runs, list):
        raise StateError(f"{name}.runs must be a list of {steps} sample(s)")
    _require(
        len(runs) == steps,
        f"{name} records {len(runs)} run(s); profile.steps is {steps}",
    )
    samples = []
    for index, raw in enumerate(runs):
        sample = _number(raw, f"{name}.runs[{index}]")
        _require(sample > 0, f"{name}.runs[{index}] must be positive")
        samples.append(sample)
    if "steps" in document:
        recorded = _integer(document.get("steps"), f"{name}.steps")
        _require(recorded == steps, f"{name}.steps is {recorded}; profile.steps is {steps}")
    return {"runs": samples, "steps": steps, "median_ms": median(samples)}
