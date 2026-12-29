# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Commands that capture timings and profiler evidence."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from flagmega.optimize import state as state_mod
from flagmega.optimize.cli.common import _current_state, _measurement, _root
from flagmega.optimize.core.errors import (
    StateError,
    TaskError,
)
from flagmega.optimize.model import task as task_mod
from flagmega.optimize.telemetry import profile as profile_mod
from flagmega.optimize.telemetry import trace as kernel_trace_mod


def _cmd_measure(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    root = _root(args)
    frozen = task_mod.load_frozen(root)
    measurement = _measurement(args, frozen)
    state = state_mod.apply_event(root, {"type": "record_measurement", "measurement": measurement})
    recorded = _find_measurement(state, measurement["id"]) or measurement
    return (
        {"measurement": recorded},
        [
            f"recorded {recorded['kind']} {recorded['id']}: "
            f"{recorded['value']:g} {recorded['unit']} ({recorded['statistic']} of "
            f"{len(recorded['runs'])} run(s), {recorded['status']})"
        ],
    )


def _find_measurement(state: dict[str, Any], measurement_id: str) -> dict[str, Any] | None:
    measurements = state.get("measurements") or {}
    pool: list[Any] = [measurements.get("baseline"), measurements.get("sota_e2e")]
    pool.extend(measurements.get("candidates") or [])
    for record in (state.get("kernels") or {}).values():
        pool.append(record.get("sota"))
        pool.extend(record.get("results") or [])
    for item in pool:
        if isinstance(item, dict) and item.get("id") == measurement_id:
            return item
    return None


def _cmd_profile(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    if getattr(args, "profile_command", None) == "capture":
        return _capture_profile(args)

    root = _root(args)
    if not args.file:
        raise TaskError(
            "profile --file is required: capture one with `flagmega opt profile capture` "
            "or pass a flagmega.profile/v1 document"
        )
    if not args.job:
        raise TaskError(
            "profile --job is required: cite the job that produced the file so the "
            "recorder can check its receipt"
        )
    path = Path(args.file).expanduser().resolve()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise TaskError(f"{path}: cannot read the profile: {error}") from error
    except json.JSONDecodeError as error:
        raise TaskError(f"{path}: the profile is not valid JSON: {error}") from error
    state = state_mod.apply_event(
        root,
        {"type": "record_profile", "profile": document, "path": str(path), "job": args.job},
    )
    recorded = state["profile"]
    data = {
        "profile": recorded,
        "path": recorded["path"],
        "job": recorded["job"],
        "hotspots": recorded["hotspots"],
    }
    lines = [
        f"profile recorded from job {recorded['job']}: {recorded['summary']}",
        f"hotspots: {', '.join(recorded['hotspots'])}",
        f"artifact {recorded['artifact_sha256'][:12]}, {recorded['steps']} steps, "
        f"{recorded['overhead_pct']:.1f}% overhead",
    ]
    return data, lines


def _capture_profile(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    document = profile_mod.capture(
        artifact=args.artifact,
        inputs=args.inputs,
        output=args.output,
        device=profile_mod.capture_device(args.device, getattr(args, "work_dir", None)),
        steps=args.steps,
        warmup=args.warmup,
        top=args.top,
        threshold=args.threshold,
        trace=args.trace,
        dump_ttgir=not args.no_ttgir,
        graph=not args.no_graph,
    )
    job_directory = Path(os.environ["FLAGMEGA_JOB_DIR"]).resolve()
    output = Path(args.output).resolve() if args.output else job_directory / "profile"
    path = output / profile_mod.PROFILE_FILENAME
    lines = [
        f"profile written: {path}",
        document["summary"],
        f"control: {document['control']['overhead_pct']:.1f}% profiling overhead; "
        f"hotspots: {', '.join(document['hotspots'])}",
    ]
    if document["control"]["overhead_pct"] > profile_mod.MAX_OVERHEAD_PCT:
        lines.append(
            f"warning: profiling overhead exceeds {profile_mod.MAX_OVERHEAD_PCT:.0f}%; "
            "the recorder will refuse this document"
        )
    if document.get("trace"):
        lines.append(f"trace: {output / document['trace']}")
    if document.get("ttgir"):
        lines.append(
            f"ttgir: {output / 'ttgir'} "
            f"({len(document['ttgir']['entries'])} program specializations pinned)")
    if document.get("graph"):
        graph = document["graph"]
        lines.append(
            f"graph: {graph['path']} "
            f"({graph['launches']} launches over {graph['window_ns'][1] / 1e6:.3f} ms)")
    return {"profile": document, "path": str(path)}, lines


def _cmd_kernel(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    command = getattr(args, "kernel_command", None)
    if command == "record":
        return _record_kernel(args)
    if command != "trace":
        raise TaskError(
            "kernel needs a subcommand: `opt kernel trace --kernel K --artifact D --input F` "
            "inside a dispatched job, then `opt kernel record --file F --job J` once it succeeded"
        )

    root = _root(args)
    state = _current_state(root)
    kernel = args.kernel
    if state.get("stage") != "KERNEL_LOOPS":
        raise StateError("kernel traces are recorded at the KERNEL_LOOPS stage")
    record = (state.get("kernels") or {}).get(kernel)
    if not isinstance(record, Mapping):
        raise TaskError(f"kernel {kernel!r} is not part of the current plan")
    programs = list(args.programs or record.get("covers") or [])
    if not programs:
        raise TaskError(
            f"kernel {kernel!r} covers no hotspot; name the programs to time with --program"
        )
    loop = state.get("loop")
    loop_id = loop.get("id") if isinstance(loop, Mapping) else None

    document, pin = kernel_trace_mod.capture(
        kernel=kernel,
        programs=programs,
        artifact=args.artifact,
        inputs=args.inputs,
        output=args.output,
        device=profile_mod.capture_device(args.device, root),
        warmup=args.warmup,
        invocation=f"loop-{loop_id}-step-1" if loop_id else None,
    )
    window_ms = pin["window_ns"][1] / 1e6
    lines = [
        f"kernel trace written: {pin['path']}",
        f"{kernel}: {len(programs)} program(s), {pin['launches']} launch(es) over {window_ms:.3f} ms",
        f"record it after this job succeeds: `flagmega opt kernel record --file {pin['path']} "
        f"--job {pin['job']['id']}`",
    ]
    return {"kernel": kernel, "trace": document, "pin": pin, "loop": loop_id}, lines


def _record_kernel(args: argparse.Namespace) -> tuple[dict[str, Any], list[str]]:
    """Pin a trace file written inside a job that has since succeeded.

    Recording is a separate step because the capture runs inside the job and a
    running job cannot satisfy the receipt check; the orchestrator records the
    file after ``opt wait`` reports success, exactly as ``opt profile --file``
    records a profile capture.
    """

    root = _root(args)
    state = _current_state(root)
    if state.get("stage") != "KERNEL_LOOPS":
        raise StateError("kernel traces are recorded at the KERNEL_LOOPS stage")
    job_id = str(args.job)
    jobs = state.get("jobs") or {}
    if job_id not in jobs:
        raise StateError(f"the kernel trace cites job {job_id!r}, which was never recorded")
    directory = str((jobs[job_id] or {}).get("job_file") or "").strip()
    if not directory:
        raise StateError(
            f"job {job_id!r} recorded no job directory; its kernel trace cannot be checked"
        )
    path = Path(args.file).expanduser()
    pin = kernel_trace_mod.pin_document(path, job={"id": job_id, "dir": directory})
    state = state_mod.apply_event(
        root, {"type": "record_kernel_trace", "kernel": pin["kernel"], "trace": pin}
    )
    recorded = ((state.get("kernels") or {}).get(pin["kernel"]) or {}).get("trace") or pin
    lines = [
        f"kernel trace recorded for {pin['kernel']}: {pin['path']}",
        f"{len(pin['programs'])} program(s), {pin['launches']} launch(es) over "
        f"{pin['window_ns'][1] / 1e6:.3f} ms from job {job_id}",
    ]
    return {"kernel": pin["kernel"], "pin": recorded}, lines
