# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Capture or recover compiler traces for a profile."""

from __future__ import annotations

import base64
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from flagmega.optimize.errors import StateError
from flagmega.optimize.profiling.backend import _EventProfiler, _profiler_rows, _rows_underattributed
from flagmega.optimize.profiling.schema import _SHA256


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


def _cached_ttgir(compiled: Any, cache_dir: str | None) -> bytes | None:
    ttgir = getattr(compiled, "asm", {}).get("ttgir")
    if isinstance(ttgir, str) and ttgir:
        return ttgir.encode("utf-8")
    key = getattr(compiled, "hash", "")
    if not cache_dir or not isinstance(key, str) or not _SHA256.fullmatch(key):
        return None
    # Triton's file cache encodes the full specialization hash in base32.
    # A symbol alone can also name a stale or differently tuned kernel.
    directory = base64.b32encode(bytes.fromhex(key)).decode("ascii").rstrip("=")
    path = Path(cache_dir) / directory / f"{compiled.name[:150]}.ttgir"
    try:
        return path.read_bytes()
    except OSError:
        return None


def _reuse_ttgir(manifest: Path, dump_dir: Path, kernels: Mapping[str, Any]) -> set[str]:
    """Fill gaps left by cache hits and return the symbols still missing."""

    from flagmega.analyze.ttgir import _TARGET_RE, _program_symbols, triton_target

    document = json.loads(manifest.read_bytes())
    dumped = {path.stem for path in dump_dir.rglob("*.ttgir")}
    missing = set(_program_symbols(document)) - dumped
    target = triton_target(str(document.get("target", "")))
    cache_dir = os.environ.get("TRITON_CACHE_DIR")
    recovered = set()
    for symbol in sorted(missing.intersection(kernels)):
        data = _cached_ttgir(kernels[symbol], cache_dir)
        if data is None:
            continue
        try:
            match = _TARGET_RE.search(data.decode("utf-8"))
        except UnicodeDecodeError:
            continue
        if match is None or (target is not None and match.group(1) != target):
            continue
        path = dump_dir / "prepared" / f"{symbol}.ttgir"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
        recovered.add(symbol)
    return missing - recovered


def _recover_operator_profile_rows(rows, steps, backend, runner, control_runs, profiled_runs, profiler):
    from flagmega.optimize.profile import _profile_windows

    if _rows_underattributed(rows, profiled_runs, steps):
        # Native profilers may miss kernels inside device graph replays.
        if not isinstance(profiler, _EventProfiler):
            control_runs, profiled_runs, profiler = _profile_windows(
                backend, runner, backend.profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
        event_profiler = getattr(backend, "event_profiler", None)
        if event_profiler is not None and _rows_underattributed(rows, profiled_runs, steps):
            control_runs, profiled_runs, profiler = _profile_windows(
                backend, runner, event_profiler(), steps, eager=True,
            )
            rows = _profiler_rows(profiler)
    return rows, control_runs, profiled_runs, profiler


def _capture_graph_document(recorder, artifact_directory, digest, device_info, created_at, graph_trace):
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
