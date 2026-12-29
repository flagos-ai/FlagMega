# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify saved timing runs against the job receipt and numerical verdict."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import gates
from flagmega.optimize.core.errors import StateError
from flagmega.optimize.state.schema import _number, _require


def _job_evidence(
    state: Mapping[str, Any],
    measurement: Mapping[str, Any],
    loop_id: str | None = None,
) -> list[float] | None:
    """A verified measurement must cite the succeeded job that produced it.

    The worker's ``done.json`` is the completion receipt, ``runs.json`` is the
    raw record, and a ``result.json`` numerical verdict must agree.  The job
    must also belong to the loop whose artifact or kernel it proves.
    """

    job_id = str(measurement.get("job") or "").strip()
    _require(
        bool(job_id),
        "a verified measurement must cite the job that produced it (`--job`); "
        "dispatch the timing run first",
    )
    jobs = state.get("jobs") or {}
    _require(job_id in jobs, f"measurement cites job {job_id!r}, which was never recorded")
    job = jobs[job_id]
    _require(
        job.get("status") == "succeeded",
        f"job {job_id!r} ended as {job.get('status')!r}; a verified measurement needs a succeeded job",
    )
    if loop_id is not None:
        _require(
            job.get("loop") == loop_id,
            f"job {job_id!r} was dispatched in loop {job.get('loop')!r}, not in loop {loop_id!r}",
        )
    directory_text = str(job.get("job_file") or "").strip()
    _require(bool(directory_text), f"job {job_id!r} recorded no job directory; its runs cannot be checked")
    directory = Path(directory_text)

    receipt_path = directory / "done.json"
    _require(receipt_path.is_file(), f"{receipt_path}: the worker receipt is missing")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{receipt_path}: cannot read the worker receipt: {error}") from error
    _require(isinstance(receipt, Mapping), f"{receipt_path}: the worker receipt must be an object")
    _require(
        receipt.get("job_id") == job_id,
        f"{receipt_path}: it names job {receipt.get('job_id')!r}, not {job_id!r}",
    )
    _require(
        receipt.get("status") == "succeeded",
        f"{receipt_path}: the worker ended as {receipt.get('status')!r}",
    )
    _require(
        receipt.get("exit_code") == 0,
        f"{receipt_path}: the worker exited {receipt.get('exit_code')!r}",
    )

    runs_document = measurement.get("runs_document")
    runs_path = directory / "runs.json"
    if runs_document is not None:
        relative = Path(runs_document)
        runs_path = (directory / relative).resolve()
        _require(
            not relative.is_absolute() and ".." not in relative.parts
            and runs_path.is_relative_to(directory.resolve()),
            "measurement.runs_document must be a relative path inside the cited job directory",
        )
    _require(runs_path.is_file(), f"{runs_path}: the worker recorded no {runs_document or 'runs.json'}")
    try:
        document = json.loads(runs_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise StateError(f"{runs_path}: cannot read the job's runs: {error}") from error
    raw = document.get("runs") if isinstance(document, Mapping) else None
    if not isinstance(raw, list):
        raise StateError(f"{runs_path}: runs must be a list of timing runs")
    _require(
        len(raw) == len(measurement["runs"]),
        f"{runs_path}: the job recorded {len(raw)} run(s); "
        f"the measurement has {len(measurement['runs'])}",
    )
    for index, (recorded, claimed) in enumerate(zip(raw, measurement["runs"], strict=True)):
        _require(
            gates.same_value(_number(recorded, f"{runs_path}:runs[{index}]"), claimed),
            f"{runs_path}: run {index + 1} is {recorded}, not {claimed:g}",
        )
    timings: list[float] | None = None
    recorded_timings = document.get("runs_ms")
    if recorded_timings is not None:
        _require(
            isinstance(recorded_timings, list),
            f"{runs_path}: runs_ms must be a list of per-run times in ms",
        )
        _require(
            len(recorded_timings) == len(raw),
            f"{runs_path}: runs_ms must list one timing per run; "
            f"it has {len(recorded_timings)}, the runs {len(raw)}",
        )
        timings = []
        for index, item in enumerate(recorded_timings):
            value = _number(item, f"{runs_path}:runs_ms[{index + 1}]")
            _require(
                value > 0,
                f"{runs_path}: runs_ms[{index + 1}] must be a positive finite number, got {item!r}",
            )
            timings.append(value)
    environment = document.get("environment")
    gpu = environment.get("gpu") if isinstance(environment, Mapping) else None
    if isinstance(gpu, str) and gpu.strip():
        _require(
            gates.hardware_ok({"hardware": gpu}, gates.policy_of(state)),
            f"{runs_path}: the job ran on {gpu!r}, not the task device",
        )

    if "numerics" in measurement:
        result_path = directory / "result.json"
        _require(result_path.is_file(), f"{result_path}: this measurement needs the job's numerical verdict")
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise StateError(f"{result_path}: cannot read the job's result: {error}") from error
        _require(isinstance(result, Mapping), f"{result_path}: the result must be an object")
        _require("numerics" in result, f"{result_path}: the job recorded no numerical verdict")
        _require(
            result.get("numerics") == measurement["numerics"],
            f"{result_path}: the job reported numerics {result.get('numerics')!r}, "
            f"not {measurement['numerics']!r}",
        )
    return timings

def _verify_measurement_job_evidence(measurement, kind, state):
    if measurement["status"] == "verified":
        loop_id = None
        if kind in ("candidate", "kernel_result", "sota_per_op"):
            loop_id = str((state.get("loop") or {}).get("id") or "")
        if kind == "sota_per_op" and state.get("phase") == "S2":
            job = (state.get("jobs") or {}).get(measurement.get("job")) or {}
            job_loop = job.get("loop")
            if job_loop and job_loop != loop_id and any(
                entry.get("loop") == job_loop for entry in state.get("history") or []
            ):
                loop_id = job_loop
                measurement["loop"] = job_loop
        timings = _job_evidence(state, measurement, loop_id)
        if timings is not None:
            measurement["runs_ms"] = timings
        else:
            measurement.pop("runs_ms", None)
    elif "job" in measurement:
        _require(
            measurement["job"] in (state.get("jobs") or {}),
            f"measurement cites job {measurement['job']!r}, which was never recorded",
        )
