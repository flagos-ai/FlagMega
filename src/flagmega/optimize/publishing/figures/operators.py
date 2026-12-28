# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive operator timing and trace data for figures."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize.core import metrics as gates
from flagmega.optimize.core.errors import FigureError, StateError
from flagmega.optimize.publishing.figures.provenance import THROUGHPUT_METRIC, _base, _sha256
from flagmega.optimize.telemetry import profile as profile_mod
from flagmega.optimize.telemetry import trace as kernel_trace_mod


def kernel_records(state: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """Every planned kernel with its latest record; a new plan moves old ones to the archive.

    The gate reads only the current plan; a figure or a dashboard that reports
    progress across loops reads the archive too.
    """

    merged: dict[str, Mapping[str, Any]] = {
        str(key): value for key, value in (state.get("kernel_archive") or {}).items()
        if isinstance(value, Mapping)
    }
    merged.update(
        {str(key): value for key, value in (state.get("kernels") or {}).items() if isinstance(value, Mapping)}
    )
    return merged


def _kernels(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    """One figure per kernel unit: its SOTA against its verified best, at one boundary."""

    from flagmega.optimize.publishing.figures.history import _bars, _measured

    documents = {}
    for kernel_id, record in sorted(kernel_records(state).items()):
        sota, best = record.get("sota"), record.get("best")
        reference = next((item for item in (sota, best) if _measured(item)), None)
        if reference is None:
            continue
        missing_sota = (
            f"no SOTA: {record.get('no_sota_reason')}" if record.get("no_sota") else "no verified SOTA measurement"
        )
        document = _bars(
            state,
            snapshot,
            sources,
            title=f"Kernel {kernel_id}: SOTA and best",
            metric=str(reference.get("metric") or "kernel metric"),
            unit=str(reference.get("unit") or ""),
            scenario=str(reference.get("boundary") or kernel_id),
            entries=[("SOTA", sota, missing_sota), ("FlagMega best", best, "no verified result yet")],
            aggregation="Each bar is the recorded statistic of one verified measurement; no interval is drawn",
        )
        if document is not None:
            documents[f"kernel-{kernel_id}"] = document
    return documents


def _kernel_swimlanes(
    state: Mapping[str, Any], sources: Path
) -> dict[str, dict[str, Any]]:
    """One swimlane per kernel whose record pins a trace, drawn from its bytes.

    The source is the normalized evidence document plus a provenance pin to an
    exact copy below ``figures/data/``; ``render_source`` refuses panels that
    differ from the pinned document, so the drawing cannot drift from what the
    tool recorded.
    """

    documents: dict[str, dict[str, Any]] = {}
    for kernel_id, record in sorted(kernel_records(state).items()):
        pin = record.get("trace")
        if not isinstance(pin, Mapping):
            continue
        job = pin.get("job")
        directory = job.get("dir") if isinstance(job, Mapping) else None
        try:
            document = kernel_trace_mod.verify_kernel_trace(
                pin, job_directory=str(directory or ""), kernel=kernel_id
            )
        except StateError as error:
            raise FigureError(f"kernel {kernel_id}: {error}") from error
        path = Path(str(pin["path"]))
        data = path.read_bytes()
        directory_path = sources.parent / "data"
        directory_path.mkdir(parents=True, exist_ok=True)
        name = f"kernel-trace-{kernel_id}.json"
        copy = directory_path / name
        if not copy.is_file() or copy.read_bytes() != data:
            copy.write_bytes(data)
        source = dict(document)
        source["provenance"] = [
            {"path": Path("..", "data", name).as_posix(), "sha256": _sha256(data)}
        ]
        documents[f"kernel-swimlane-{kernel_id}"] = source
    return documents


def _graph_trace(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    """The device timeline the loop's capture recorded, one lane per program.

    The trace is a pinned artifact of the run, not a pasted number: the source
    copies the hashed file below ``figures/data/`` and pins both bytes, so the
    rendered tick marks are reproducible from the bundle alone.
    """

    from flagmega.runtime.profiling.graph_trace import normalize_trace

    profile = state.get("profile")
    if not isinstance(profile, Mapping):
        return None
    evidence = profile.get("graph_evidence")
    if not evidence:
        return None
    path = Path(str(evidence))
    if not path.is_file():
        raise FigureError(
            f"{path}: the pinned graph trace is missing; run `flagmega opt profile capture` again"
        )
    try:
        data = path.read_bytes()
        trace = normalize_trace(json.loads(data.decode("utf-8")), error_cls=StateError)
    except (OSError, ValueError) as error:
        raise FigureError(f"{path}: {error}") from error
    except StateError as error:
        raise FigureError(f"{path}: {error}") from error

    data_directory = sources.parent / "data"
    data_directory.mkdir(parents=True, exist_ok=True)
    copy = data_directory / path.name
    if not copy.is_file() or copy.read_bytes() != data:
        copy.write_bytes(data)

    rows = []
    interval_index = 0
    for name, launches in _group_launches(trace["launches"]).items():
        intervals = []
        for launch in launches:
            interval_index += 1
            intervals.append(
                {
                    "id": f"i{interval_index:04d}",
                    "start_ns": launch["start_ns"],
                    "end_ns": launch["end_ns"],
                    "kind": "tensor",
                    "evidence": "observed_activity",
                }
            )
        count = len(intervals)
        rows.append(
            {
                "label": f"{name} ({count} launch{'es' if count != 1 else ''})",
                "status": "captured",
                "intervals": intervals,
            }
        )
    inference = gates.policy_of(state)["workload"].get("mode") == "inference"
    step_label = "inference step" if inference else "decode step"
    metric = "Device timeline" if inference else THROUGHPUT_METRIC
    document = _base(
        state,
        "graph",
        snapshot,
        sources,
        title=f"Device timeline of one {step_label}",
        metric=metric,
        unit="ns",
        x_axis="revision",
        invocation=f"loop-{profile.get('loop')}-step-{trace['step']}",
        timebase={
            "source": trace["clock"]["source"],
            "resolution_ns": trace["clock"]["resolution_ns"],
            "alignment": "validated_common",
        },
        scope="whole_model",
        window_ns=list(trace["window_ns"]),
        rows=rows,
    )
    document["provenance"].append(
        {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(data)}
    )
    return document


def _group_launches(launches: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for launch in launches:
        grouped.setdefault(str(launch["name"]), []).append(launch)
    return grouped


def _probed_unavailable_backends(
    state: Mapping[str, Any], sota: Mapping[str, Any] | None
) -> list[tuple[str, None, str]]:
    from flagmega.optimize.publishing.figures.history import _clean_note

    if not isinstance(sota, Mapping):
        return []
    job_id = str(sota.get("job") or "").strip()
    if not job_id:
        return []
    job = ((state.get("jobs") or {}).get(job_id)) or {}
    job_dir_text = str(job.get("job_file") or "").strip()
    if not job_dir_text:
        return []
    job_dir = Path(job_dir_text)
    if not job_dir.is_dir():
        return []
    skip = {"job.json", "done.json", "command.json", "runs.json", "result.json"}
    extra: list[tuple[str, None, str]] = []
    seen_labels: set[str] = set()
    for candidate in sorted(job_dir.glob("*.json")):
        if candidate.name in skip:
            continue
        try:
            if candidate.stat().st_size > 2 * 1024 * 1024:
                continue
            doc = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, Mapping):
            continue
        revisions = doc.get("revisions") if isinstance(doc.get("revisions"), Mapping) else {}
        for backend_name, rev in sorted(revisions.items()):
            probe = doc.get(backend_name)
            if not isinstance(probe, Mapping):
                continue
            if probe.get("status") not in {"unsupported", "unavailable"} and not probe.get("exit_code"):
                continue
            short_rev = str(rev)[:8] if isinstance(rev, str) and rev else ""
            label = f"{backend_name}@{short_rev}" if short_rev and "@" not in str(backend_name) else str(backend_name)
            if label in seen_labels:
                continue
            seen_labels.add(label)
            arch = probe.get("gguf_architecture")
            exit_code = probe.get("exit_code")
            reason_detail = _clean_note(probe.get("reason") or f"{backend_name} E2E unsupported")
            prefix = f"{label} E2E unsupported"
            if arch:
                prefix += f" on {arch}"
            if exit_code is not None:
                prefix += f" (exit {exit_code})"
            extra.append((label, None, f"{prefix}: {reason_detail}"))
    return extra


def _matching_verified_measurement(state: Mapping[str, Any], digest: str) -> Mapping[str, Any] | None:
    from flagmega.optimize.publishing.figures.history import _measured

    measurements = state.get("measurements") or {}
    pool: list[Any] = [
        measurements.get("best"),
        *reversed(measurements.get("candidates") or []),
        measurements.get("baseline"),
    ]
    for item in pool:
        if (
            isinstance(item, Mapping)
            and _measured(item)
            and item.get("numerics") != "fail"
            and item.get("artifact_sha256") == digest
        ):
            return item
    return None


def _operator_latency(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    profile = state.get("profile")
    if not isinstance(profile, Mapping) or not profile.get("path"):
        return None
    path = Path(str(profile["path"]))
    if not path.is_file():
        return None
    try:
        data = path.read_bytes()
        normalized = profile_mod.normalize_profile(json.loads(data.decode("utf-8")))
    except (OSError, ValueError, StateError):
        return None
    if not normalized.get("operators"):
        return None
    matched = _matching_verified_measurement(state, str(normalized["artifact"]["sha256"]))
    if matched is None:
        return None

    data_directory = sources.parent / "data"
    data_directory.mkdir(parents=True, exist_ok=True)
    copy = data_directory / "operator-profile.json"
    if not copy.is_file() or copy.read_bytes() != data:
        copy.write_bytes(data)

    measurement_id = str(matched["id"])
    steps = int(normalized["steps"])
    rows = [
        {
            "label": str(op["name"]),
            "operator": str(op["name"]),
            "value": float(op["device_ms"]) / steps,
            "status": "measured",
            "measurement_ids": [measurement_id],
        }
        for op in normalized["operators"]
    ]
    document = _base(
        state,
        "operators",
        snapshot,
        sources,
        title="Per-operator device time",
        metric="Mean device time per decode step",
        unit="ms",
        sort_by="value_desc",
        aggregation=f"Summed device time per operator across {steps} profiled step(s), divided by the number of steps.",
        measurement_ids=[measurement_id],
        rows=rows,
    )
    document["provenance"].append(
        {"path": Path("..", "data", copy.name).as_posix(), "sha256": _sha256(data)}
    )
    return document
