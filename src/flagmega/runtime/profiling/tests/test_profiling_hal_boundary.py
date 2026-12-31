# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for the runtime/profiling -> DeviceHal boundary."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.errors import ArtifactError
from flagmega.runtime.hal import (
    BaseDeviceHal,
    DiagnosticTargetSpec,
    builtin_device_hal,
)
from flagmega.runtime.profiling import diagnostic_resources, graph_trace


def _fake_namespace(device_name: str, stream_attr: str):
    event = SimpleNamespace(record=lambda stream: None, elapsed_time=lambda end: 0.001)
    return SimpleNamespace(
        current_device=lambda: 0,
        get_device_properties=lambda device: SimpleNamespace(name=device_name),
        Event=lambda *, enable_timing: event,
        current_stream=lambda *args: SimpleNamespace(**{stream_attr: 1}),
        synchronize=lambda *args: None,
    )


def test_torch_event_clock_delegates_labels_and_resolution_to_device_hal():
    cuda_torch = SimpleNamespace(cuda=_fake_namespace("RTX 5090", "cuda_stream"), version=SimpleNamespace(hip=None))
    cuda_clock = graph_trace.TorchEventClock(cuda_torch, "cuda:0")
    assert cuda_clock.source == "CUDA events on RTX 5090"
    assert cuda_clock.resolution_ns == 500

    hip_torch = SimpleNamespace(cuda=_fake_namespace("Radeon RX 9070", "cuda_stream"), version=SimpleNamespace(hip="6.3"))
    hip_clock = graph_trace.TorchEventClock(hip_torch, "cuda:0")
    assert hip_clock.source == "HIP events on Radeon RX 9070"
    assert hip_clock.resolution_ns == 500

    gcu_torch = SimpleNamespace(gcu=_fake_namespace("Enflame S60", "gcu_stream"))
    gcu_clock = graph_trace.TorchEventClock(gcu_torch, "gcu:0")
    assert gcu_clock.source == "GCU events on Enflame S60"
    assert gcu_clock.resolution_ns == 500

    npu_torch = SimpleNamespace(npu=_fake_namespace("Ascend910B", "npu_stream"))
    npu_clock = graph_trace.TorchEventClock(npu_torch, "npu:0")
    assert npu_clock.source == "NPU events on Ascend910B"
    assert npu_clock.resolution_ns == 1


def test_device_hal_declares_diagnostic_resource_target_spec():
    sm90_spec = builtin_device_hal("nvidia-sm90").diagnostic_resource_target_spec("nvidia-sm90")
    assert sm90_spec == DiagnosticTargetSpec(
        codegen_backend="triton",
        native_target={"backend": "cuda", "arch": 90, "warp_size": 32},
    )
    for target in ("nvidia-sm89", "nvidia-sm120", "amd-gfx1201", "ascend-910", "enflame-gcu400"):
        assert builtin_device_hal(target).diagnostic_resource_target_spec(target) is None


def test_diagnostic_resources_follow_hal_target_spec_without_profiling_edits(monkeypatch):
    class CustomHal(BaseDeviceHal):
        platform = "custom"

        def diagnostic_resource_target_spec(self, target: str) -> DiagnosticTargetSpec | None:
            if target == "custom-arch1":
                return DiagnosticTargetSpec(
                    codegen_backend="triton",
                    native_target={"backend": "custom", "arch": 1, "warp_size": 64},
                )
            return None

    hal = CustomHal()
    monkeypatch.setattr(diagnostic_resources, "builtin_device_hal", lambda target: hal)

    spec = diagnostic_resources._require_diagnostic_target_spec("custom-arch1", "triton")
    assert spec.native_target == {"backend": "custom", "arch": 1, "warp_size": 64}

    with pytest.raises(ArtifactError, match="unsupported diagnostic backend/target"):
        diagnostic_resources._require_diagnostic_target_spec("custom-arch1", "cpp")
    with pytest.raises(ArtifactError, match="unsupported diagnostic backend/target"):
        diagnostic_resources._require_diagnostic_target_spec("other-target", "triton")

    contract = hal.build_resource_contract({"num_warps": 4}, "custom-arch1", diagnostic_resources=None)
    assert contract.compute_num_warps == 4
    with pytest.raises(ArtifactError, match="require the NVIDIA SM90"):
        hal.build_resource_contract({"num_warps": 4}, "other-target", diagnostic_resources=object())


def test_runtime_profiling_contains_no_vendor_hardcoding():
    profiling_dir = Path(graph_trace.__file__).resolve().parent
    forbidden = ("nvidia-sm90", "torch_npu", "get_cann_version", 'kind == "npu"', "kind == 'npu'")
    for path in sorted(profiling_dir.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name} still hardcodes {token!r}; move it into runtime/hal/."
