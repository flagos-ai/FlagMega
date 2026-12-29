# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture or recover compiler traces for a profile."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flagmega.optimize.core.errors import StateError
from flagmega.optimize.telemetry.profile.backend import _EventProfiler, _profiler_rows, _rows_underattributed


def _step_with_compiled_kernels(runner: Any) -> dict[str, Any]:
    """Observe prepared specializations during one untimed step."""

    from flagmega.runtime.backends.triton.prepared import PreparedKernel

    kernels: dict[str, Any] = {}
    original = PreparedKernel.launch

    def launch(kernel: Any, *arguments: Any, stream: Any = None, **options: Any) -> None:
        original(kernel, *arguments, stream=stream, **options)
        compiled = kernel.compiled_kernel
        kernels.setdefault(compiled.name, compiled)

    PreparedKernel.launch = launch
    try:
        runner.step()
    finally:
        PreparedKernel.launch = original
    return kernels


def _recover_operator_profile_rows(
    rows: list[dict[str, Any]],
    steps: int,
    backend: Any,
    runner: Any,
    control_runs: list[float],
    profiled_runs: list[float],
    profiler: Any,
    run_windows: Callable[..., tuple[list[float], list[float], Any]],
) -> tuple[list[dict[str, Any]], list[float], list[float], Any]:
    if _rows_underattributed(rows, profiled_runs, steps):
        # Native profilers may miss kernels inside device graph replays.
        if not isinstance(profiler, _EventProfiler):
            control_runs, profiled_runs, profiler = run_windows(
                backend, runner, backend.profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
        event_profiler = getattr(backend, "event_profiler", None)
        if event_profiler is not None and _rows_underattributed(rows, profiled_runs, steps):
            control_runs, profiled_runs, profiler = run_windows(
                backend, runner, event_profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
    return rows, control_runs, profiled_runs, profiler


def _capture_graph_document(
    recorder: Any,
    artifact_directory: Path,
    digest: str,
    device_info: Mapping[str, Any],
    created_at: str,
    graph_trace: Any,
) -> dict[str, Any] | None:
    if recorder is not None:
        try:
            return recorder.document(
                artifact={"path": str(artifact_directory), "sha256": digest},
                device=device_info,
                created_at=created_at,
            )
        except graph_trace.GraphTraceError as error:
            raise StateError(f"graph trace: {error}") from error
    return None


@contextmanager
def _disable_graph_replay() -> Iterator[None]:
    key = "FLAGMEGA_DISABLE_DEVICE_GRAPH"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous
