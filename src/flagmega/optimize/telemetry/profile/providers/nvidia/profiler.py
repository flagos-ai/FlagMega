# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CUDA profiler provider for optimization telemetry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class CudaProfilerProvider:
    """Default PyTorch CUDA profiler and device-property extractor."""

    extension_hint: str = "the accelerator extension"

    def build_profiler(self, torch: Any, device: Any, fallback: Callable[[], Any]) -> Any:
        del torch, device, fallback
        from torch.profiler import ProfilerActivity, profile

        return profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        )

    def device_info(self, torch: Any, namespace: Any, properties: Any) -> dict[str, str]:
        del namespace
        info: dict[str, str] = {}
        major, minor = getattr(properties, "major", None), getattr(properties, "minor", None)
        if major is not None and minor is not None:
            info["capability"] = f"{major}.{minor}"
        if torch.version.cuda:
            info["cuda"] = str(torch.version.cuda)
        return info
