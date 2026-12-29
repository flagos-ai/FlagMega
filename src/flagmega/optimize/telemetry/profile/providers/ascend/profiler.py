# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU profiler provider for optimization telemetry."""

from __future__ import annotations

import importlib
import json
import os
import sys
from collections.abc import Callable, Mapping
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

from flagmega.optimize.telemetry.profile.schema import TRACE_FILENAME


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


class AscendProfilerProvider:
    """Ascend NPU profiler and CANN device-property extractor."""

    extension_hint: str = "torch_npu"

    def build_profiler(self, torch: Any, device: Any, fallback: Callable[[], Any]) -> Any:
        del torch, device
        try:
            from torch_npu import profiler
        except ImportError:
            return fallback()
        with redirect_stdout(sys.stderr):
            native = profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                record_shapes=False,
            )
        return _NpuProfiler(native)

    def device_info(self, torch: Any, namespace: Any, properties: Any) -> dict[str, str]:
        del torch, namespace
        info: dict[str, str] = {}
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
        return info
