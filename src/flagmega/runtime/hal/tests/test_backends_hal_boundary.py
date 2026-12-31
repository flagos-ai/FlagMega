# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for runtime/backends -> DeviceHal boundaries and directory layout."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.backends.cpp import cpp_launch, cpp_profiling
from flagmega.runtime.backends.cpp import runtime as cpp_runtime
from flagmega.runtime.backends.triton import runtime as triton_runtime
from flagmega.runtime.backends.triton.precompiled import bundle as precompiled_bundle
from flagmega.runtime.backends.triton.precompiled import identity as precompiled_identity
from flagmega.runtime.hal import builtin_device_hal
from flagmega.runtime.hal.cpu.hal import CpuDeviceHal, cpu_host_isa


def test_cpu_hal_owns_execution_contract_validation(monkeypatch):
    hal = CpuDeviceHal()
    monkeypatch.setattr("flagmega.runtime.hal.cpu.hal.cpu_host_isa", lambda: frozenset({"asimd", "sve2"}))
    hal.validate_execution_contract({
        "cpu_execution": {
            "execution_policy": "emulated-grid/v1",
            "target_architecture": "aarch64",
            "required_isa": ["sve2"],
        },
    })
    with pytest.raises(RuntimeContractError, match="unsupported or undetectable host ISA"):
        hal.validate_execution_contract({
            "cpu_execution": {
                "execution_policy": "emulated-grid/v1",
                "target_architecture": "aarch64",
                "required_isa": ["svebf16"],
            },
        })
    assert callable(cpu_host_isa)


def test_cpp_program_stream_dispatches_non_cuda_streams_via_hal():
    events = []
    dev = SimpleNamespace(type="gcu", name="gcu:0")
    current_stream = SimpleNamespace(device=dev, gcu_stream=10)
    external_stream = SimpleNamespace(device=dev, gcu_stream=20, record_event=lambda: None)

    @contextmanager
    def device_ctx(target_dev):
        events.append(("dev", target_dev))
        yield

    @contextmanager
    def stream_ctx(stream):
        events.append(("stream", stream.gcu_stream))
        yield

    gcu = SimpleNamespace(
        device=device_ctx,
        stream=stream_ctx,
        current_stream=lambda target_dev: current_stream,
        default_stream=lambda target_dev: SimpleNamespace(device=dev, gcu_stream=0),
    )
    torch = SimpleNamespace(gcu=gcu, device=lambda target_dev: dev)

    with cpp_launch._cpp_program_stream(torch, "gcu:0", external_stream) as selected:
        assert selected is external_stream
    assert events == [("dev", "gcu:0"), ("stream", 20)]


def test_device_hal_declares_cold_staging_and_direct_binary_capabilities():
    nv = builtin_device_hal("nvidia-sm120")
    assert nv.supports_cold_expert_staging("nvidia-sm120") is True
    assert nv.supports_cold_expert_staging("nvidia-sm90") is False
    assert nv.supports_direct_binary_param_types([(0, "*fp16"), (1, "i32")]) is True
    assert nv.direct_binary_integer_fits("i32", 42) is True

    ascend = builtin_device_hal("ascend-910")
    assert ascend.supports_cold_expert_staging("ascend-910") is False
    assert ascend.supports_direct_binary_param_types([(0, "*fp16")]) is False


def test_runtime_backends_static_hal_and_layout_boundaries():
    for module in (cpp_launch, cpp_profiling, cpp_runtime):
        text = Path(module.__file__).resolve().read_text(encoding="utf-8")
        assert "torch.cuda" not in text, f"{module.__name__} still hardcodes torch.cuda"
        assert ".cuda_stream" not in text, f"{module.__name__} still hardcodes .cuda_stream"

    for module in (precompiled_bundle, precompiled_identity):
        text = Path(module.__file__).resolve().read_text(encoding="utf-8")
        assert "runtime.hal.nvidia.direct_cubin" not in text, (
            f"{module.__name__} must obtain direct binary loaders through DeviceHal"
        )
        assert "torch.cuda" not in text, f"{module.__name__} still hardcodes torch.cuda"

    triton_text = Path(triton_runtime.__file__).resolve().read_text(encoding="utf-8")
    assert "nvidia-sm120" not in triton_text

    triton_dir = Path(triton_runtime.__file__).resolve().parent
    flat_modules = {p.name for p in triton_dir.glob("*.py")}
    assert flat_modules == {
        "__init__.py",
        "kernel_programs.py",
        "prepared.py",
        "prepared_resources.py",
        "program_arguments.py",
        "runtime.py",
        "staged_launch.py",
        "triton_preparation.py",
        "triton_submission.py",
    }

    cpp_dir = Path(cpp_runtime.__file__).resolve().parent
    assert not (cpp_dir / "platforms").exists()

    from flagmega.hosting.runtime_host import RuntimeHost

    host = RuntimeHost.create_default()
    for target in ("nvidia-sm120", "spacemit-k3", "hexagon-v81", "cpu-aarch64"):
        assert host.packages.resolve("tir_call_graph_cpp/v1", target).factory is cpp_runtime.create_cpp_tir_runtime
        assert host.packages.resolve("multi_bucket.tir_call_graph_cpp/v1", target).factory is (
            cpp_runtime.CppCallGraphRuntime
        )
