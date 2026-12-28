# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Feature regression: orthogonal HostHal x DeviceHal memory & transfer abstraction."""

from __future__ import annotations

import ctypes
import sys

import pytest

from flagmega.lint import evaluate_lint_gate
from flagmega.lint.rules.arch.isolation import NO_DIRECT_DRIVER_IN_MEMORY
from flagmega.runtime.hal import (
    AmdDeviceHal,
    BaseHostHal,
    CpuDeviceHal,
    HostHal,
    LinuxHostHal,
    NvidiaDeviceHal,
    SpacemitDeviceHal,
    active_device_hal,
    builtin_device_hal,
    current_host_hal,
)


def test_host_hal_resolution_and_mmap_pread(tmp_path):
    host_hal = current_host_hal()
    assert isinstance(host_hal, HostHal)
    if sys.platform.startswith("linux"):
        assert isinstance(host_hal, LinuxHostHal)
    else:
        assert isinstance(host_hal, BaseHostHal)
    assert host_hal.page_size() >= 4096

    payload = b"flagmega-host-hal-test" * 512
    path = tmp_path / "sample.bin"
    path.write_bytes(payload)
    with open(path, "rb") as handle:
        mapping = host_hal.map_readonly(handle.fileno(), len(payload))
        try:
            assert bytes(mapping[:32]) == payload[:32]
            assert isinstance(host_hal.advise_mapping(mapping, "WILLNEED"), bool)
            assert host_hal.pread(handle.fileno(), 22, 0) == b"flagmega-host-hal-test"
            buf = (ctypes.c_ubyte * 22)()
            read_n = host_hal.pread_into(handle.fileno(), ctypes.addressof(buf), 22, 0)
            assert read_n == 22
            assert bytes(buf) == b"flagmega-host-hal-test"
        finally:
            mapping.close()


def test_device_hal_unified_memory_vs_discrete_offload_capabilities():
    cpu_hal = builtin_device_hal("cpu-aarch64")
    k3_hal = builtin_device_hal("spacemit-k3")
    nv_hal = builtin_device_hal("nvidia-sm120")
    amd_hal = builtin_device_hal("amd-gfx1201")

    assert isinstance(cpu_hal, CpuDeviceHal) and cpu_hal.is_unified_memory is True
    assert isinstance(k3_hal, SpacemitDeviceHal) and k3_hal.is_unified_memory is True
    assert isinstance(nv_hal, NvidiaDeviceHal) and nv_hal.is_unified_memory is False
    assert nv_hal.supports_async_offload is True
    assert isinstance(amd_hal, AmdDeviceHal) and amd_hal.is_unified_memory is False
    assert amd_hal.supports_async_offload is True

    # Unified-memory DeviceHal turns host registration & memcpy into zero-copy / host-copy.
    src = (ctypes.c_ubyte * 16)(*range(16))
    dst = (ctypes.c_ubyte * 16)()
    assert cpu_hal.register_host_readonly(ctypes.addressof(src), 16) == ctypes.addressof(src)
    cpu_hal.unregister_host(ctypes.addressof(src))
    cpu_hal.memcpy_h2d_async(ctypes.addressof(dst), ctypes.addressof(src), 16, None)
    assert bytes(dst) == bytes(range(16))
    assert active_device_hal("cpu").is_unified_memory is True


def test_lint_forbids_direct_driver_cdll_in_runtime_memory():
    report = evaluate_lint_gate(rules=(NO_DIRECT_DRIVER_IN_MEMORY,))
    assert report["ok"] is True, report["findings"]
    assert report["findings"] == []
