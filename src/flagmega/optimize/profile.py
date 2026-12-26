# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Tool-owned profiling for the optimization workflow.

A profile decides where whole loops of work go, so the tool owns the default
capture, the operator table, the derived hotspots, and the provenance around
them.  Agents may add kernel-level instrumentation on top, but the document
they hand to ``flagmega opt profile`` must satisfy this schema and carry the
job that produced it.

The capture core is deliberately backend-injectable: tests drive it without
CUDA, and ``flagmega opt profile capture`` supplies the torch backend.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from flagmega.optimize.errors import StateError
from flagmega.optimize.profiling.backend import _EventProfiler as _EventProfiler
from flagmega.optimize.profiling.backend import _profiler_rows
from flagmega.optimize.profiling.backend import _TorchBackend as _TorchBackend
from flagmega.optimize.profiling.runner import _ArtifactRunner as _ArtifactRunner
from flagmega.optimize.profiling.schema import DEFAULT_STEPS as DEFAULT_STEPS
from flagmega.optimize.profiling.schema import DEFAULT_THRESHOLD_PCT as DEFAULT_THRESHOLD_PCT
from flagmega.optimize.profiling.schema import DEFAULT_TOP as DEFAULT_TOP
from flagmega.optimize.profiling.schema import DEFAULT_WARMUP as DEFAULT_WARMUP
from flagmega.optimize.profiling.schema import MAX_OVERHEAD_PCT as MAX_OVERHEAD_PCT
from flagmega.optimize.profiling.schema import MIN_STEPS as MIN_STEPS
from flagmega.optimize.profiling.schema import PROFILE_FILENAME as PROFILE_FILENAME
from flagmega.optimize.profiling.schema import PROFILE_SCHEMA as PROFILE_SCHEMA
from flagmega.optimize.profiling.schema import TRACE_FILENAME as TRACE_FILENAME
from flagmega.optimize.profiling.schema import _integer, _now, _number, _require
from flagmega.optimize.profiling.schema import derive_hotspots as derive_hotspots
from flagmega.optimize.profiling.schema import normalize_profile as normalize_profile
from flagmega.optimize.profiling.schema import verify_graph_trace as verify_graph_trace
from flagmega.optimize.profiling.trace import (
    _capture_graph_document,
    _disable_graph_replay,
    _recover_operator_profile_rows,
    _reuse_ttgir,
    _step_with_compiled_kernels,
)
from flagmega.optimize.task import atomic_write_text


def capture_device(device: str | None, work_dir: str | Path | None = None) -> str:
    """Resolve an omitted PyTorch device from the active optimization task."""
    if device is not None:
        return device

    from flagmega.optimize import jobs
    from flagmega.optimize.task import discover_work_dir

    root = work_dir or os.environ.get("FLAGMEGA_WORK_DIR") or discover_work_dir(Path.cwd())
    hardware = jobs.task_device(root) if root is not None else {}
    if hardware.get("vendor") == "espressif":
        raise StateError("Capture on ESP32-P4 with a dispatched board harness and record its profile or trace.")
    if hardware.get("vendor") == "spacemit":
        board = hardware.get("model") or "SpacemiT"
        raise StateError(
            f"Capture on {board} with a dispatched remote board harness and record its profile or trace."
        )
    return "npu:0" if hardware.get("vendor") == "ascend" else "cuda:0"


def capture(
    *,
    artifact: str | Path,
    inputs: Sequence[str | Path],
    output: str | Path | None = None,
    device: str | None = None,
    steps: int = DEFAULT_STEPS,
    warmup: int = DEFAULT_WARMUP,
    top: int = DEFAULT_TOP,
    threshold: float = DEFAULT_THRESHOLD_PCT,
    trace: bool = False,
    job_id: str | None = None,
    job_dir: str | Path | None = None,
    command: Sequence[str] | None = None,
    now: str | None = None,
    backend: Any = None,
    dump_ttgir: bool = False,
    graph: bool = True,
) -> dict[str, Any]:
    """Capture the default workload profile for one artifact.

    The capture runs four windows against fresh runtime state: ``warmup``
    untimed steps, ``steps`` unprofiled control steps, ``steps`` profiled
    steps, and one step inside the graph-trace recorder.  The control window is
    what makes ``CPU overhead acceptable`` a measured claim instead of an
    assumption; the trace window times every program boundary on the device
    clock, so the graph plan reasons about a timeline the tool recorded.
    """

    steps = _integer(steps, "steps")
    _require(
        steps >= MIN_STEPS,
        f"profile capture needs at least {MIN_STEPS} steps; one sample cannot separate signal from noise",
    )
    warmup = _integer(warmup, "warmup")
    _require(warmup >= 0, "warmup must not be negative")
    top = _integer(top, "top")
    _require(top >= 1, "top must be at least 1")
    threshold = _number(threshold, "threshold")
    _require(0 < threshold <= 100, "threshold must be in (0, 100]")

    job_id = (job_id or os.environ.get("FLAGMEGA_JOB_ID") or "").strip()
    job_dir_text = (
        str(job_dir) if job_dir is not None else (os.environ.get("FLAGMEGA_JOB_DIR") or "")
    ).strip()
    _require(
        bool(job_id and job_dir_text),
        "profile capture must run inside a dispatched job (`flagmega opt dispatch --gpu auto -- ...`) "
        "so the profile cites the job that produced it",
    )
    job_directory = Path(job_dir_text).resolve()
    output_directory = Path(output).resolve() if output is not None else job_directory / "profile"
    _require(
        output_directory.is_relative_to(job_directory),
        f"profile capture must write inside the job directory {job_directory}, "
        f"not {output_directory}; the recorder proves the job wrote the file",
    )

    artifact_directory = Path(artifact).resolve()
    manifest = artifact_directory / "artifact.json"
    _require(
        manifest.is_file(),
        f"{manifest}: profile capture needs an executable artifact directory "
        "(`flagmega compile ... --emit-executable --output <dir>`)",
    )
    manifest_bytes = manifest.read_bytes()
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if dump_ttgir:
        from flagmega.analyze.ttgir import supports_ttgir

        dump_ttgir = supports_ttgir(str(json.loads(manifest_bytes).get("target", "")))

    input_paths = [Path(path) for path in inputs]
    _require(bool(input_paths), "profile capture needs at least one --input tensor")

    device = capture_device(device)
    backend = backend or _TorchBackend(device)
    with ExitStack() as cleanup_stack:
        dump_directory: Path | None = None
        previous_env: dict[str, str | None] = {}
        if dump_ttgir:
            dump_directory = Path(cleanup_stack.enter_context(TemporaryDirectory(prefix="flagmega-ttgir-raw-")))
            for key, value in {
                "TRITON_KERNEL_DUMP": "1",
                "TRITON_DUMP_DIR": str(dump_directory),
            }.items():
                previous_env[key] = os.environ.get(key)
                os.environ[key] = value
        return _capture_with_dump_dir(
            artifact_directory=artifact_directory,
            manifest=manifest,
            digest=digest,
            input_paths=input_paths,
            output_directory=output_directory,
            job_directory=job_directory,
            job_id=job_id,
            device=device,
            steps=steps,
            warmup=warmup,
            top=top,
            threshold=threshold,
            trace=trace,
            dump_ttgir=dump_ttgir,
            graph=graph,
            command=command,
            backend=backend,
            now=now,
            dump_directory=dump_directory,
            previous_env=previous_env,
        )


def _capture_with_dump_dir(
    *,
    artifact_directory: Path,
    manifest: Path,
    digest: str,
    input_paths: list[Path],
    output_directory: Path,
    job_directory: Path,
    job_id: str,
    device: str,
    steps: int,
    warmup: int,
    top: int,
    threshold: float,
    trace: bool,
    dump_ttgir: bool,
    graph: bool,
    command: Sequence[str] | None,
    backend: Any,
    now: str | None,
    dump_directory: Path | None,
    previous_env: dict[str, str | None],
) -> dict[str, Any]:
    runner_args = (artifact_directory, tuple(str(path) for path in input_paths), device)
    runner: Any = None
    compiled_kernels: dict[str, Any] = {}
    recorder: Any = None
    graph_trace: Any = None
    rows: list[Any] = []
    try:
        runner = backend.runner(*runner_args)
        runner.reset()
        for index in range(warmup):
            if index == 0 and dump_directory is not None:
                compiled_kernels = _step_with_compiled_kernels(runner)
                continue
            runner.step()
        backend.synchronize()

        profiler = backend.profiler()
        control_runs, profiled_runs, profiler = _profile_windows(
            backend, runner, profiler, steps, eager=isinstance(profiler, _EventProfiler),
        )

        output_directory.mkdir(parents=True, exist_ok=True)
        rows = _profiler_rows(profiler)
        rows, control_runs, profiled_runs, profiler = _recover_operator_profile_rows(
            rows, steps, backend, runner, control_runs, profiled_runs, profiler,
        )
        if trace:
            backend.export_trace(profiler, output_directory / TRACE_FILENAME)
        if graph:
            # One untimed step on a fresh state: the same work the measured
            # windows run, timed at every program boundary instead of summed.
            from flagmega.runtime.profiling import graph_trace as graph_trace_mod

            graph_trace = graph_trace_mod
            recorder = graph_trace_mod.GraphTrace(backend.graph_clock())
            with recorder:
                runner.reset()
                recorder.begin_step()
                runner.step()
                recorder.end_step()
        if dump_directory is not None:
            if warmup == 0:
                runner.reset()
                compiled_kernels = _step_with_compiled_kernels(runner)
                backend.synchronize()
            missing = _reuse_ttgir(manifest, dump_directory, compiled_kernels)
            compiled_kernels.clear()
            if missing:
                # A fresh runner rebuilds the JIT functions. Resetting the
                # existing runner can still hit Triton's in-process cache.
                backend.synchronize()
                runner.close()
                runner = None
                previous_env["TRITON_ALWAYS_COMPILE"] = os.environ.get("TRITON_ALWAYS_COMPILE")
                os.environ["TRITON_ALWAYS_COMPILE"] = "1"
                runner = backend.runner(*runner_args)
                runner.reset()
                runner.step()
                backend.synchronize()
    finally:
        try:
            if runner is not None:
                runner.close()
        finally:
            for key, value in previous_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    _require(
        bool(rows),
        "the profiler saw no device work; "
        "check --device, the artifact's target, and the input tensor",
    )
    device_info = backend.device_info()
    created_at = now or _now()
    graph_document = _capture_graph_document(recorder, artifact_directory, digest, device_info, created_at, graph_trace)
    payload: dict[str, Any] = {
        "schema": PROFILE_SCHEMA,
        "created_at": created_at,
        "artifact": {"path": str(artifact_directory), "sha256": digest},
        "device": device_info,
        "command": list(command) if command is not None else list(sys.argv),
        "job": {"id": job_id, "dir": str(job_directory)},
        "inputs": [str(path) for path in input_paths],
        "steps": steps,
        "warmup": warmup,
        "top": top,
        "threshold": threshold,
        "control": {
            "unprofiled": {"runs": control_runs, "steps": steps},
            "profiled": {"runs": profiled_runs, "steps": steps},
        },
        "operators": rows,
    }
    if dump_ttgir:
        from flagmega.analyze.ttgir import collect_ttgir_evidence, write_ttgir_evidence

        assert dump_directory is not None
        evidence = collect_ttgir_evidence(artifact_directory, dump_directory)
        payload["ttgir"] = write_ttgir_evidence(
            evidence, output_directory / "ttgir", dump_dir=dump_directory)
    if trace:
        payload["trace"] = TRACE_FILENAME
    if graph_document is not None:
        assert graph_trace is not None
        data = (json.dumps(graph_document, indent=2, sort_keys=True) + "\n").encode("utf-8")
        trace_path = output_directory / graph_trace.GRAPH_TRACE_FILENAME
        trace_path.write_bytes(data)
        payload["graph"] = {
            "path": str(trace_path),
            "sha256": hashlib.sha256(data).hexdigest(),
            "step": graph_document["step"],
            "steps": graph_document["steps"],
            "launches": len(graph_document["launches"]),
            "window_ns": list(graph_document["window_ns"]),
            "clock": dict(graph_document["clock"]),
        }
    document = normalize_profile(payload)
    atomic_write_text(
        output_directory / PROFILE_FILENAME,
        json.dumps(document, indent=2, sort_keys=True) + "\n",
    )
    return document


def _profile_windows(
    backend: Any, runner: Any, profiler: Any, steps: int, *, eager: bool,
) -> tuple[list[float], list[float], Any]:
    # Use the same execution mode for the control and profiled windows.
    with _disable_graph_replay() if eager else nullcontext():
        runner.reset()
        control_runs = [_timed_step(backend, runner) for _ in range(steps)]
        runner.reset()
        with profiler as active:
            profiled_runs = [_timed_step(backend, runner) for _ in range(steps)]
        backend.synchronize()
    return control_runs, profiled_runs, active


def _timed_step(backend: Any, runner: Any) -> float:
    backend.synchronize()
    started = backend.clock()
    runner.step()
    backend.synchronize()
    return (backend.clock() - started) * 1000.0
