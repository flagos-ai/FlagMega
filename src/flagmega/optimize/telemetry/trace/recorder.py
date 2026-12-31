# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture kernel timings from bounded profiling windows."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import StateError

DEFAULT_WARMUP = 2


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def capture(
    *,
    kernel: str,
    programs: Sequence[str],
    artifact: str | Path,
    inputs: Sequence[str | Path],
    output: str | Path | None = None,
    device: str | None = None,
    warmup: int = DEFAULT_WARMUP,
    job_id: str | None = None,
    job_dir: str | Path | None = None,
    invocation: str | None = None,
    step_label: str = "decode step",
    now: str | None = None,
    backend: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Time one decode step and pin ``kernel``'s program lifetimes inside the job.

    The capture must run inside a dispatched job, writes below that job's
    directory, and records the artifact manifest's digest, so the state can
    prove both the producer and the build the swimlane describes.
    """

    from flagmega.optimize.telemetry.trace.schema import (
        KERNEL_TRACE_FILENAME,
        _integer,
        _nonempty,
        _programs,
        _require,
        build_document,
        write_document,
    )

    kernel = _nonempty(kernel, "kernel")
    names = _programs(list(programs), "programs")
    warmup = _integer(warmup, "warmup")
    _require(warmup >= 0, "warmup must not be negative")

    job_id = (job_id or os.environ.get("FLAGMEGA_JOB_ID") or "").strip()
    job_dir_text = (
        str(job_dir) if job_dir is not None else (os.environ.get("FLAGMEGA_JOB_DIR") or "")
    ).strip()
    _require(
        bool(job_id and job_dir_text),
        "kernel trace capture must run inside a dispatched job "
        "(`flagmega opt dispatch --gpu auto -- ...`) so the trace cites the job that produced it",
    )
    job_directory = Path(job_dir_text).resolve()
    output_directory = Path(output).resolve() if output is not None else job_directory / "kernel-trace"
    _require(
        output_directory.is_relative_to(job_directory),
        f"kernel trace capture must write inside the job directory {job_directory}, "
        f"not {output_directory}; the recorder proves the job wrote the file",
    )

    artifact_directory = Path(artifact).resolve()
    manifest = artifact_directory / "artifact.json"
    _require(
        manifest.is_file(),
        f"{manifest}: kernel trace capture needs an executable artifact directory "
        "(`flagmega compile ... --emit-executable --output <dir>`)",
    )
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()

    input_paths = [Path(path) for path in inputs]
    _require(bool(input_paths), "kernel trace capture needs at least one --input tensor")

    from flagmega.optimize.telemetry.profile import _TorchBackend, capture_device

    device = capture_device(device)
    if backend is None:
        backend = _TorchBackend(device)
    runner = backend.runner(artifact_directory, tuple(str(path) for path in input_paths), device)
    recorder: Any = None
    try:
        runner.reset()
        for _ in range(warmup):
            runner.step()
        backend.synchronize()

        from flagmega.runtime.profiling import graph_trace as graph_trace_mod

        recorder = graph_trace_mod.GraphTrace(backend.graph_clock())
        with recorder:
            runner.reset()
            recorder.begin_step()
            runner.step()
            recorder.end_step()
    finally:
        runner.close()

    assert recorder is not None
    created_at = now or _now()
    try:
        trace = recorder.document(
            artifact={"path": str(artifact_directory), "sha256": digest},
            device=backend.device_info(),
            created_at=created_at,
        )
    except graph_trace_mod.GraphTraceError as error:
        raise StateError(f"kernel trace: {error}") from error
    document = build_document(
        trace, kernel=kernel, programs=names, invocation=invocation
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    pin = write_document(
        document,
        output_directory / KERNEL_TRACE_FILENAME,
        job={"id": job_id, "dir": str(job_directory)},
    )
    return document, pin
