# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Derive the run's figures and dashboard from the recorded state.

The collector never types a number: every value in a figure source comes from
a measurement in the run state, carries that measurement's id, and the source
pins a frozen snapshot of the state it was derived from.  The maintained
renderer then validates and draws each source, so a figure an agent hands the
user is always reproducible with ``flagmega opt figures render``.

    collect(work_dir) -> {"snapshot": ..., "figures": [...], "dashboard": ...}
    publish(work_dir, output) -> the same figures copied as a self-contained bundle

Outputs live in ``figures/`` under the run directory:

    snapshots/state-<sha12>.json   the frozen state the sources pin
    sources/<name>.json            figure sources (bound to packaged templates)
    <name>.svg                     rendered figures
    dashboard.md                   the human dashboard, rebuilt on every collect
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from flagmega.optimize import gates, hook
from flagmega.optimize import kernel_trace as kernel_trace_mod
from flagmega.optimize import state as state_mod
from flagmega.optimize import task as task_mod
from flagmega.optimize.errors import FigureError, StateError
from flagmega.optimize.render import swimlane as swimlane_renderer
from flagmega.optimize.render import workspace as renderer

FIGURES_DIR = "figures"

#: Every rate figure is plotted in this unit: the state machine decides on the
#: task metric, but a reader compares runs and frameworks in tokens/s.
THROUGHPUT_METRIC = "Decode throughput"
THROUGHPUT_UNIT = "tokens/s"


def figures_dir(work_dir: str | Path) -> Path:
    return task_mod.optimize_dir(work_dir) / FIGURES_DIR


# ---------------------------------------------------------------------------
# rendering one source


def _protected_output(target: Path) -> bool:
    """A rendered figure must never land in the run state or the job table.

    Check the requested path as well as its resolved location, so a symlink
    named ``optimize/state`` (or pointing into one) cannot hide the target.
    """

    for candidate in (target.absolute(), target.resolve()):
        parts = candidate.parts
        pairs = set(zip(parts, parts[1:]))
        if ("optimize", "state") in pairs or ("optimize", "jobs") in pairs:
            return True
        if candidate.name in ("task.yaml", "task.frozen.yaml", "task.frozen.sha256") and candidate.parent.name == "optimize":
            return True
    return False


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


def _check_derivation(
    source: Path,
    row: Mapping[str, Any],
    measurement: Mapping[str, Any],
    derivation: Any,
    measurement_id: str,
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
    for index, (left, right) in enumerate(zip(copied, recorded), start=1):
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
    rates = [float(tokens) * 1000.0 / float(timing) for timing in recorded]
    derived = gates.summarize(rates, statistic)
    plotted = row.get("value")
    if type(plotted) not in (int, float) or not gates.same_value(plotted, derived):
        raise FigureError(
            f"{source}: row value {plotted!r} differs from the derived throughput for "
            f"measurement {measurement_id!r} ({derived!r})"
        )


def _check_pinned_rows(data: Mapping[str, Any], source: Path) -> None:
    """A row that names a measurement must match the pinned state, not only its hash."""

    for pin in data.get("provenance") or []:
        if not isinstance(pin, Mapping):
            continue
        path = (source.parent / str(pin.get("path") or "")).resolve()
        if not path.is_file():
            continue
        try:
            snapshot = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(snapshot, Mapping) or snapshot.get("schema") != state_mod.STATE_SCHEMA:
            continue
        index = _measurement_index(snapshot)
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
                    _check_derivation(source, row, measurement, row["derivation"], str(measurement_id))
                    continue
                value = row.get("value")
                if value is not None:
                    recorded = measurement.get("value")
                    if not isinstance(recorded, (int, float)) or not gates.same_value(value, recorded):
                        raise FigureError(
                            f"{source}: row value {value!r} differs from measurement "
                            f"{measurement_id!r} ({recorded!r})"
                        )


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


def _validated_svg(source: Path) -> str:
    """Validate one collected source with the renderer its data requires."""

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


def render_source(source: str | Path, output: str | Path | None = None) -> Path:
    """Validate ``source`` with the maintained renderer and write its SVG."""

    source = Path(source)
    target = Path(output) if output is not None else source.parent.parent / f"{source.stem}.svg"
    if source.resolve() == target.resolve():
        raise FigureError("the output would overwrite the figure source")
    if _protected_output(target):
        raise FigureError("the output would write the run state; figures belong under optimize/figures")
    svg = _validated_svg(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=target.parent,
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    try:
        with temporary:
            temporary.write(svg)
        os.replace(temporary.name, target)
    except BaseException:
        Path(temporary.name).unlink(missing_ok=True)
        raise
    return target


def template(template_id: str) -> dict[str, Any]:
    """The packaged template ``template_id`` with the binding a source records."""

    try:
        path = renderer.template_path(template_id)
    except ValueError as error:
        raise FigureError(str(error)) from error
    document = json.loads(path.read_text(encoding="utf-8"))
    document["template_binding"] = renderer.template_binding(template_id)
    return document


# ---------------------------------------------------------------------------
# deriving sources from the state


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _provenance(source: Path) -> list[Mapping[str, Any]]:
    """The pins a written source records; an unreadable source pins nothing more."""

    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    pins = document.get("provenance") if isinstance(document, Mapping) else None
    return [pin for pin in pins or [] if isinstance(pin, Mapping)]


def _snapshot(directory: Path, state: Mapping[str, Any]) -> Path:
    payload = (json.dumps(state, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path = directory / "snapshots" / f"state-{_sha256(payload)[:12]}.json"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return path


def _base(state: Mapping[str, Any], template_id: str, snapshot: Path, sources: Path, **values: Any) -> dict[str, Any]:
    """A source bound to ``template_id``: its kind and role come from the template, never from the caller."""

    policy = gates.policy_of(state)
    definition = json.loads(renderer.template_path(template_id).read_text(encoding="utf-8"))
    workload = policy.get("workload") or {}
    device = policy.get("device") or {}
    cohort = (
        f"{state.get('task')}: {device.get('model', '?')}, {workload.get('mode', '?')} batch "
        f"{workload.get('batch', '?')}; {policy['boundary']}"
    )
    document: dict[str, Any] = {
        "schema_version": 1,
        "synthetic": False,
        "cohort": cohort,
        "provenance": [
            {"path": Path("..", snapshot.relative_to(sources.parent)).as_posix(), "sha256": _sha256(snapshot.read_bytes())}
        ],
        **values,
        "kind": definition["kind"],
        "template_binding": renderer.template_binding(template_id),
    }
    for key in ("chart_role", "group_by"):
        if key in definition:
            document[key] = definition[key]
        else:
            document.pop(key, None)
    return document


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


def _history(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    """One point per closed big loop, plotted in tokens/s.

    A point is "achieved" only when it beats the previous achieved point by more
    than the task's noise band, which is the same rule that moves ``best``; the
    achievement status stays on the task metric, while the plotted value is the
    recorded statistic of the raw times, so a bandwidth or latency target still
    yields a throughput curve.
    """

    policy = gates.policy_of(state)
    direction = policy["direction"]
    tokens = _tokens_per_step(policy)
    baseline = state["measurements"].get("baseline")
    if not _measured(baseline):
        return None
    candidates = [item for item in state["measurements"].get("candidates") or [] if _measured(item)]
    series = "best verified"
    rows: list[dict[str, Any]] = []
    labels = {"0": "baseline"}
    milestones: list[dict[str, Any]] = []

    baseline_point = _throughput_point(baseline, tokens)
    if isinstance(baseline_point, str):
        rows.append(
            {
                "label": series,
                "x": 0,
                "value": None,
                "reason": baseline_point,
                "point_id": "baseline",
                "main_improvement": "Starting baseline",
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
                "main_improvement": "Starting baseline",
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
            rows.append({"label": series, "x": index, "value": None,
                         "reason": f"{loop} closed as {entry.get('outcome')} without a verified candidate"})
            continue
        best = measured[0]
        for item in measured[1:]:
            if _better(direction, float(item["value"]), float(best["value"])):
                best = item
        value = float(best["value"])
        achieved = gates.gain_ok(direction, previous_value, value, policy["noise_pct"])
        improvement = str(entry.get("rationale") or entry.get("outcome"))
        point = _throughput_point(best, tokens)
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
    return _base(
        state,
        "milestones",
        snapshot,
        sources,
        title="End-to-end result per big loop",
        metric=THROUGHPUT_METRIC,
        unit=THROUGHPUT_UNIT,
        x_axis="milestone",
        direction="higher",
        uncertainty_method=(
            f"Each point is its measurement's statistic of tokens per step over the recorded times; "
            f"a gain within {policy['noise_pct']:g}% of the task metric is no-gain"
        ),
        rows=rows,
        x_labels=labels,
        milestones=milestones,
    )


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


def _comparison(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, Any] | None:
    policy = gates.policy_of(state)
    measurements = state["measurements"]
    sota = measurements.get("sota_e2e")
    sota_label = f"SOTA ({sota['software']})" if isinstance(sota, Mapping) and sota.get("software") else "SOTA"
    return _bars(
        state,
        snapshot,
        sources,
        title="End to end: baseline, best, and SOTA",
        metric=THROUGHPUT_METRIC,
        unit=THROUGHPUT_UNIT,
        scenario=str(state.get("task")),
        entries=[
            ("baseline", measurements.get("baseline"), "no verified baseline recorded"),
            ("FlagMega best", measurements.get("best"), "no verified best yet"),
            (sota_label, sota, "no verified SOTA measurement recorded"),
        ],
        aggregation=(
            f"Each bar is the recorded statistic of one verified measurement converted to {THROUGHPUT_UNIT}; "
            "no interval is drawn"
        ),
        tokens_per_step=_tokens_per_step(policy),
    )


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

    from flagmega.runtime.graph_trace import normalize_trace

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
        trace = normalize_trace(json.loads(data.decode("utf-8")))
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
    document = _base(
        state,
        "graph",
        snapshot,
        sources,
        title="Device timeline of one decode step",
        metric=THROUGHPUT_METRIC,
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


def derive(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    """``{name: source}`` for every figure the state supports."""

    derived: dict[str, dict[str, Any]] = {}
    for name, builder in (
        ("history", _history),
        ("comparison", _comparison),
        ("graph-trace", _graph_trace),
    ):
        document = builder(state, snapshot, sources)
        if document is not None:
            derived[name] = document
    derived.update(_kernels(state, snapshot, sources))
    derived.update(_kernel_swimlanes(state, sources))
    return derived


# ---------------------------------------------------------------------------
# dashboard


def _cell(value: Any) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def dashboard(state: Mapping[str, Any], figures: Sequence[str]) -> str:
    """The Markdown dashboard: derived, never edited, rebuilt on every collect."""

    from flagmega.optimize import brief as brief_mod

    policy = gates.policy_of(state)
    unit = policy["unit"]
    measurements = state["measurements"]
    lines = [
        f"# {state.get('task')} — optimization dashboard",
        "",
        "Generated by `flagmega opt figures collect` from the run state; do not edit by hand.",
        "",
        f"- phase: **{state.get('phase')}**" + (f" / {state['stage']}" if state.get("stage") else ""),
        f"- revision: {state.get('revision')} (updated {state.get('updated_at')})",
        f"- metric: {policy['metric']} ({unit}, {policy['direction']} is better) at {policy['boundary']}",
        f"- next: {brief_mod.next_action(state)}",
        "",
        "## End to end",
        "",
        "| Measurement | Value | Runs | Status | Id |",
        "| --- | --- | --- | --- | --- |",
    ]
    for label, item in (("baseline", measurements.get("baseline")), ("best", measurements.get("best")),
                        ("SOTA", measurements.get("sota_e2e"))):
        if isinstance(item, Mapping):
            lines.append(
                f"| {label} | {_cell(item.get('value'))} {unit} | {_cell(item.get('runs'))} | "
                f"{_cell(item.get('status'))} | {_cell(item.get('id'))} |"
            )
        else:
            lines.append(f"| {label} | — | — | not recorded | — |")
    rows = [
        gates.kernel_row(state, kernel_id, record) for kernel_id, record in sorted(kernel_records(state).items())
    ]
    if rows:
        lines += ["", "## Kernels", "", "| Kernel | Status | Detail |", "| --- | --- | --- |"]
        lines += [f"| {_cell(row['id'])} | {_cell(row['status'])} | {_cell(row['detail'])} |" for row in rows]
    history = state.get("history") or []
    if history:
        lines += ["", "## Big loops", "", "| Loop | Phase | Outcome | Best after | Rationale |",
                  "| --- | --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(entry.get('loop'))} | {_cell(entry.get('phase'))} | {_cell(entry.get('outcome'))} | "
            f"{_cell(entry.get('best_after'))} | {_cell(entry.get('rationale'))} |"
            for entry in history
        ]
    jobs = state.get("jobs") or {}
    if jobs:
        lines += ["", "## Jobs", "", "| Job | Kind | Label | Status |", "| --- | --- | --- | --- |"]
        lines += [
            f"| {_cell(job_id)} | {_cell(record.get('action'))} | {_cell(record.get('label'))} | "
            f"{_cell(record.get('status'))} |"
            for job_id, record in sorted(jobs.items())
        ]
    if figures:
        lines += ["", "## Figures", ""] + [f"- [{name}]({name}.svg)" for name in figures]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# collect


def collect(work_dir: str | Path) -> dict[str, Any]:
    """Freeze the state, derive and render every figure, and rebuild the dashboard."""

    state = state_mod.load_state(work_dir)
    if state is None:
        raise StateError("no run state yet; record the baseline first")
    # Hash what the figures boundary will read back, before derived timing
    # evidence is attached to the in-memory copy.
    digest = state_mod.figures_digest(state)
    state_mod.attach_timing_evidence(state)
    directory = figures_dir(work_dir)
    sources = directory / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    snapshot = _snapshot(directory, state)
    rendered = []
    for name, document in derive(state, snapshot, sources).items():
        source = sources / f"{name}.json"
        source.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        rendered.append({"name": name, "source": str(source), "svg": str(render_source(source, directory / f"{name}.svg"))})
    board = directory / "dashboard.md"
    board.write_text(dashboard(state, [item["name"] for item in rendered]), encoding="utf-8")
    # The manifest is how the figures boundary knows the bundle still describes
    # the run: it is written last, so a half-written bundle never passes.
    manifest = {
        "schema": "flagmega.optimize-figures/v1",
        "digest": digest,
        "revision": state.get("revision"),
        "snapshot": str(snapshot),
        "dashboard": str(board),
        "figures": [item["name"] for item in rendered],
    }
    (directory / "HEAD.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "snapshot": str(snapshot),
        "revision": state.get("revision"),
        "figures": rendered,
        "dashboard": str(board),
    }


def publish(work_dir: str | Path, output: str | Path | None = None) -> dict[str, Any]:
    """Collect the run's figures, then copy one self-contained bundle to ``output``.

    The bundle keeps the ``sources/<name>.json`` and ``../snapshots/state-*.json``
    layout, because every source pins the frozen state it was derived from; the
    renderer reproduces each SVG from the bundle alone, wherever it lives.  The
    same state copies the same bytes, so a published bundle is reviewable in git.
    """

    root = Path(work_dir)
    if output is None:
        run = task_mod.optimize_dir(root)
        target = (run if run == root / hook.WORK_DIR_NAME else root) / FIGURES_DIR
    else:
        target = Path(output)
    for probe in (target / "sources" / "figure.json", target / "snapshots" / "state.json"):
        if _protected_output(probe):
            raise FigureError("the output would write the run state; figures belong under optimize/figures")
    if target.exists() and not target.is_dir():
        raise FigureError(f"{target}: the output must be a directory")
    report = collect(root)
    snapshot = Path(report["snapshot"])
    data_root = (figures_dir(root) / "data").resolve()
    pairs = [(snapshot, target / "snapshots" / snapshot.name)]
    for item in report["figures"]:
        source, svg = Path(item["source"]), Path(item["svg"])
        pairs.append((source, target / "sources" / source.name))
        pairs.append((svg, target / svg.name))
        for pin in _provenance(source):
            pinned = (source.parent / str(pin.get("path") or "")).resolve()
            try:
                relative = pinned.relative_to(data_root)
            except ValueError:
                continue
            pairs.append((pinned, target / "data" / relative))
    files = []
    for source_path, destination in pairs:
        if destination.resolve() == source_path.resolve():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source_path.read_bytes())
        files.append(str(destination))
    return {
        "output": str(target),
        "snapshot": str(target / "snapshots" / snapshot.name),
        "figures": [item["name"] for item in report["figures"]],
        "files": files,
    }
