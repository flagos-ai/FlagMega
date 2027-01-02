# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.hosting.runtime_host import RuntimeHost
from flagmega.runtime.core import loader
from flagmega.runtime.hal import (
    ACCELERATOR_TYPES,
    CanaanDeviceHal,
    accelerator_device_types,
    builtin_device_hal,
    device_hal_for_type,
)


def test_canaan_hal_registration_and_properties():
    hal = builtin_device_hal("k230")
    assert isinstance(hal, CanaanDeviceHal)
    props = hal.query_device_properties("k230:0", "k230")
    assert (props.platform, props.device_index, props.sm_count, props.warp_size) == ("canaan", 0, 1, 1)
    assert props.max_shared_memory_bytes == 0
    assert not hal.supports_triton_step_graph("k230")
    assert not hal.supports_device_graph("k230")
    assert "k230" not in accelerator_device_types()
    assert "k230" not in ACCELERATOR_TYPES
    assert device_hal_for_type("k230") is None


@pytest.mark.parametrize("device", ["k230", "k230:0"])
def test_canaan_hal_validates_device_in_both_directions(device):
    hal = builtin_device_hal("k230")
    hal.validate_device(None, device, "k230")
    with pytest.raises(RuntimeContractError, match=f"^Device {device} requires a K230 artifact\\.$"):
        hal.validate_target_device(device, "cpu-aarch64")


@pytest.mark.parametrize("device", ["cpu", "cuda:0", "k230:1"])
def test_canaan_hal_rejects_invalid_device(device):
    hal = builtin_device_hal("k230")
    with pytest.raises(RuntimeContractError, match=r"^K230 packages require device k230 or k230:0\.$"):
        hal.validate_device(None, device, "k230")


@pytest.mark.parametrize(("target", "device", "message"), [
    ("k230", "cpu", r"^K230 packages require device k230 or k230:0\.$"),
    ("cpu-aarch64", "k230", r"^Device k230 requires a K230 artifact\.$"),
    ("nvidia-sm90", "k230:0", r"^Device k230:0 requires a K230 artifact\.$"),
    ("unregistered", "k230:1", r"^Device k230:1 requires a K230 artifact\.$"),
])
def test_loader_rejects_target_device_mismatch(tmp_path, monkeypatch, target, device, message):
    host = RuntimeHost.create_default()
    monkeypatch.setattr(loader, "load_artifact", lambda *args, **kwargs: ({"target": target}, None, None))

    def unexpected_runtime(*args, **kwargs):
        pytest.fail("Device admission must run before runtime creation")

    monkeypatch.setattr(loader, "_create_runtime", unexpected_runtime)
    with pytest.raises(RuntimeContractError, match=message):
        host.load(tmp_path, device=device)


def test_loader_uses_registered_target_hal(tmp_path, monkeypatch):
    calls = []

    class TrackingHal(CanaanDeviceHal):
        def validate_target_device(self, device, target):
            calls.append(("validate", device, target))
            super().validate_target_device(device, target)

    def load_device(device):
        calls.append(("load", device))
        return runtime

    host = RuntimeHost.create_default()
    host.register_hal(TrackingHal())
    runtime = SimpleNamespace(load=load_device)
    monkeypatch.setattr(loader, "load_artifact", lambda *args, **kwargs: ({"target": "k230"}, None, None))
    monkeypatch.setattr(loader, "_create_runtime", lambda *args, **kwargs: runtime)
    assert host.load(tmp_path, device="k230:0") is runtime
    assert calls == [("validate", "k230:0", "k230"), ("load", "k230:0")]
