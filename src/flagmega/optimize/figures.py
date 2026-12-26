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

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize.errors import FigureError
from flagmega.optimize.figure_data.comparisons import _comparison as _comparison
from flagmega.optimize.figure_data.comparisons import _comparisons
from flagmega.optimize.figure_data.history import _history as _history
from flagmega.optimize.figure_data.operators import _graph_trace, _kernel_swimlanes, _kernels, _operator_latency
from flagmega.optimize.figure_data.operators import kernel_records as kernel_records
from flagmega.optimize.figure_data.provenance import FIGURES_DIR as FIGURES_DIR
from flagmega.optimize.figure_data.provenance import PHASES as PHASES
from flagmega.optimize.figure_data.provenance import PREFILL_THROUGHPUT_METRIC as PREFILL_THROUGHPUT_METRIC
from flagmega.optimize.figure_data.provenance import SCENARIO_BREAKDOWN_SCHEMA as SCENARIO_BREAKDOWN_SCHEMA
from flagmega.optimize.figure_data.provenance import THROUGHPUT_METRIC as THROUGHPUT_METRIC
from flagmega.optimize.figure_data.provenance import THROUGHPUT_UNIT as THROUGHPUT_UNIT
from flagmega.optimize.figure_data.provenance import _protected_output
from flagmega.optimize.figure_data.provenance import figures_dir as figures_dir
from flagmega.optimize.figure_data.publish import _REPORT_FIGURE_LINK as _REPORT_FIGURE_LINK
from flagmega.optimize.figure_data.publish import collect as collect
from flagmega.optimize.figure_data.publish import publish as publish
from flagmega.optimize.figure_data.publish import verify_report_figures as verify_report_figures
from flagmega.optimize.figure_data.scenarios import _extract_prompt_scenario_timings as _extract_prompt_scenario_timings
from flagmega.optimize.figure_data.verify import _validate_scenario_breakdown as _validate_scenario_breakdown
from flagmega.optimize.figure_data.verify import _validated_svg
from flagmega.optimize.figure_data.verify import validate_source as validate_source
from flagmega.optimize.render import workspace as renderer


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
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(svg)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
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


def derive(state: Mapping[str, Any], snapshot: Path, sources: Path) -> dict[str, dict[str, Any]]:
    """``{name: source}`` for every figure the state supports."""

    derived: dict[str, dict[str, Any]] = {}
    history = _history(state, snapshot, sources)
    if history is not None:
        derived["history"] = history
    derived.update(_comparisons(state, snapshot, sources))
    for name, builder in (
        ("operator-latency", _operator_latency),
        ("graph-trace", _graph_trace),
    ):
        document = builder(state, snapshot, sources)
        if document is not None:
            derived[name] = document
    derived.update(_kernels(state, snapshot, sources))
    derived.update(_kernel_swimlanes(state, sources))
    return derived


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
