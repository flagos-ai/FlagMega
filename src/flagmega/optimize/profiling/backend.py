# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Profiling backends and operator event attribution."""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from flagmega.optimize.errors import StateError
from flagmega.optimize.profiling.runner import _ArtifactRunner
from flagmega.optimize.profiling.schema import TRACE_FILENAME
from flagmega.runtime.hal import device_namespace, torch_stream


def _rows_underattributed(
    rows: Sequence[Mapping[str, Any]], profiled_runs: Sequence[float], steps: int,
) -> bool:
    if not rows:
        return True
    if not profiled_runs or not all(math.isfinite(run) and run > 0 for run in profiled_runs):
        return False
    attributed_ms = sum(float(row.get("device_ms", 0.0)) for row in rows)
    return attributed_ms < 0.05 * (median(profiled_runs) * max(steps, 1))


def _profiler_rows(profiler: Any) -> list[dict[str, Any]]:
    """Merge profiler rows into the device-time table the schema records."""

    merged: dict[str, dict[str, Any]] = {}
    for row in profiler.key_averages():
        name = str(getattr(row, "key", "") or "").strip()
        if not name:
            continue
        microseconds = getattr(row, "self_device_time_total", None)
        if microseconds is None:
            microseconds = getattr(row, "self_npu_time_total", None)
        if microseconds is None:
            microseconds = getattr(row, "self_cuda_time_total", 0.0)
        try:
            microseconds = float(microseconds)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(microseconds) or microseconds <= 0:
            continue
        calls = getattr(row, "count", 1)
        try:
            calls = max(int(calls), 1)
        except (TypeError, ValueError):
            calls = 1
        entry = merged.setdefault(name, {"name": name, "calls": 0, "device_ms": 0.0})
        entry["calls"] += calls
        entry["device_ms"] += microseconds / 1000.0
    return list(merged.values())


class _TorchBackend:
    def __init__(self, device: str) -> None:
        try:
            import torch
        except ImportError as error:  # pragma: no cover - torch ships with FlagTree
            raise StateError("profile capture requires PyTorch") from error
        self.torch = torch
        try:
            self.namespace = device_namespace(torch, device)
        except ImportError as error:
            kind = str(device).partition(":")[0]
            extension = {"npu": "torch_npu", "gcu": "torch_gcu"}.get(kind, "the accelerator extension")
            raise StateError(f"profile capture requires {extension}") from error
        self.device = torch.device(device)
        if self.namespace is None:
            raise StateError(f"profile capture needs a CUDA, NPU, or GCU device, got {device!r}")
        if not self.namespace.is_available():
            raise StateError(
                f"profile capture needs a visible {self.device.type.upper()} device; "
                "dispatch the capture with --gpu"
            )

    def runner(self, artifact: Path, inputs: tuple[str, ...], device: str) -> _ArtifactRunner:
        return _ArtifactRunner(self.torch, artifact, inputs, device)

    def profiler(self) -> Any:
        if self.device.type == "npu":
            try:
                from torch_npu import profiler
            except ImportError:
                return self.event_profiler()
            with redirect_stdout(sys.stderr):
                native = profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                    record_shapes=False,
                )
            return _NpuProfiler(native)


        from torch.profiler import ProfilerActivity, profile

        return profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        )

    def synchronize(self) -> None:
        self.namespace.synchronize(self.device)

    def clock(self) -> float:
        return time.perf_counter()

    def device_info(self) -> dict[str, str]:
        torch = self.torch
        properties = self.namespace.get_device_properties(self.device)
        info = {"model": properties.name, "torch": str(torch.__version__)}
        if self.device.type == "npu":
            npu = importlib.import_module("torch_npu")
            info["npu"] = str(npu.__version__)
            cube = getattr(properties, "cube_core_num", None)
            vector = getattr(properties, "vector_core_num", None)
            if cube is not None and vector is not None:
                info["capability"] = f"c220-{cube}aic-{vector}aiv"
            try:
                from triton.backends.ascend.utils import get_cann_version
            except ImportError:
                pass
            else:
                cann = get_cann_version()
                if cann:
                    info["cann"] = ".".join(map(str, cann))
        else:
            major, minor = getattr(properties, "major", None), getattr(properties, "minor", None)
            if major is not None and minor is not None:
                info["capability"] = f"{major}.{minor}"
            if torch.version.cuda:
                info["cuda"] = str(torch.version.cuda)
        identifier = getattr(properties, "uuid", None)
        if identifier:
            info["uuid"] = str(identifier)
        try:
            import triton
        except ImportError:  # pragma: no cover - FlagTree provides triton
            pass
        else:
            info["triton"] = str(getattr(triton, "__version__", ""))
        return {key: value for key, value in info.items() if value}

    def export_trace(self, profiler: Any, path: Path) -> None:
        export = getattr(profiler, "export", None)
        if export is not None:
            export(path)
        else:
            profiler.export_chrome_trace(str(path))

    def event_profiler(self) -> _EventProfiler:
        return _EventProfiler(self.torch, self.device)

    def graph_clock(self) -> Any:
        from flagmega.runtime.profiling import graph_trace

        return graph_trace.TorchEventClock(self.torch, self.device)


def _npu_kernel_event(event: Mapping[str, Any]) -> bool:
    # CANN 9.0 exports hardware tasks without a category. Host API events
    # lack a kernel task type even when the API name mentions a launch.
    task_type = event.get("args", {}).get("Task Type", "")
    return (
        event.get("ph") == "X" and bool(event.get("name")) and "dur" in event
        and (event.get("cat") == "kernel" or str(task_type).startswith("KERNEL_"))
    )


class _NpuProfiler:
    """Read kernel durations from torch_npu's exported device timeline."""

    def __init__(self, profiler: Any) -> None:
        self.profiler = profiler
        self._trace = b"{}"
        self._directory: TemporaryDirectory | None = None

    def __enter__(self) -> _NpuProfiler:
        self._directory = TemporaryDirectory()
        key = "ASCEND_WORK_PATH"
        previous = os.environ.get(key)
        os.environ[key] = self._directory.name
        try:
            with redirect_stdout(sys.stderr):
                self.profiler.__enter__()
        except BaseException:
            self._directory.cleanup()
            raise
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        return self

    def __exit__(self, *exc: Any) -> bool:
        assert self._directory is not None
        directory, self._directory = self._directory, None
        with directory as scratch, redirect_stdout(sys.stderr):
            self.profiler.__exit__(*exc)
            if exc[0] is None:
                path = Path(scratch) / TRACE_FILENAME
                self.profiler.export_chrome_trace(str(path))
                if path.is_file():
                    self._trace = path.read_bytes()
        return False

    def key_averages(self) -> list[Any]:
        document = json.loads(self._trace)
        events = document if isinstance(document, list) else document.get("traceEvents", [])
        return [
            SimpleNamespace(key=event["name"], count=1, self_device_time_total=event["dur"])
            for event in events
            if _npu_kernel_event(event)
        ]

    def export(self, path: Path) -> None:
        path.write_bytes(self._trace)


class _EventProfiler:
    """Per-launch device-event profile for hosts without profiler attribution.

    Some driver/wheel combinations reject CUPTI with
    ``CUPTI_ERROR_INVALID_DEVICE`` even though the kernels run.  Device events
    need no profiler privilege, so this records one start/end pair around each
    prepared kernel launch and merges the elapsed times by kernel name.  The
    document is the same operator table the profiler path derives.
    """

    def __init__(self, torch: Any, device: Any = None) -> None:
        self.device = device
        self.namespace = device_namespace(torch, device)
        self.records: list[tuple[str, Any, Any, float]] = []
        self._original: Any = None

    def __enter__(self) -> _EventProfiler:
        from flagmega.runtime.backends.triton.prepared import PreparedKernel

        self._original = PreparedKernel.launch
        profiler = self
        original = self._original

        def launch(kernel: Any, *arguments: Any, stream: Any = None, **options: Any) -> None:
            target = profiler._stream(stream)
            start = profiler.namespace.Event(enable_timing=True)
            end = profiler.namespace.Event(enable_timing=True)
            start.record(target)
            original(kernel, *arguments, stream=stream, **options)
            end.record(target)
            name = str(getattr(getattr(kernel, "compiled_kernel", None), "name", "kernel"))
            profiler.records.append((name, start, end, time.perf_counter()))

        PreparedKernel.launch = launch
        return self

    def __exit__(self, *exc: Any) -> bool:
        from flagmega.runtime.backends.triton.prepared import PreparedKernel

        if self._original is not None:
            PreparedKernel.launch = self._original
        return False

    def _stream(self, stream: Any) -> Any:
        return torch_stream(self.namespace, self.device, stream)

    def key_averages(self) -> list[Any]:
        args = () if self.device is None else (self.device,)
        self.namespace.synchronize(*args)
        merged: dict[str, list[float]] = {}
        for name, start, end, _ in self.records:
            entry = merged.setdefault(name, [0.0, 0.0])
            entry[0] += float(start.elapsed_time(end))
            entry[1] += 1
        return [
            SimpleNamespace(key=name, count=int(entry[1]), self_device_time_total=entry[0] * 1000.0)
            for name, entry in merged.items()
        ]

    def export(self, path: Path) -> None:
        args = () if self.device is None else (self.device,)
        self.namespace.synchronize(*args)
        base = self.records[0][3] if self.records else 0.0
        events = [
            {
                "name": name,
                "ph": "X",
                "ts": (stamp - base) * 1_000_000.0,
                "dur": float(start.elapsed_time(end)) * 1000.0,
                "pid": 0,
                "tid": 0,
            }
            for name, start, end, stamp in self.records
        ]
        path.write_text(json.dumps({"traceEvents": events}) + "\n", encoding="utf-8")
