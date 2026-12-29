# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The Hexagon runtime pieces that need no DSP: buffer views over host memory."""

import ctypes
from pathlib import Path

import torch

from flagmega.runtime.hal.hexagon.hal import HexagonBuffer


def test_buffer_views_alias_the_buffer_memory():
    import flagmega.runtime.hal.hexagon.hal as hexagon_hal

    hexagon_dir = Path(hexagon_hal.__file__).resolve().parent
    assert (hexagon_dir / "common" / "flagmega_hexagon_host.c").is_file()
    assert not (hexagon_dir.parent.parent / "device").exists()
    storage = (ctypes.c_ubyte * 64)()
    buffer = HexagonBuffer(fd=-1, address=ctypes.addressof(storage), nbytes=64)
    floats = buffer.tensor(torch.float32, (2, 4))
    floats.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
    assert floats.data_ptr() == buffer.address
    assert torch.equal(buffer.tensor(torch.float32)[:8], torch.arange(8, dtype=torch.float32))
    assert bytes(storage)[4:8] == torch.tensor([1.0]).numpy().tobytes()


def test_verified_hexagon_adapter_submits_dmabuf_views_and_releases_temporary_buffers():
    from types import SimpleNamespace

    from flagmega.runtime.backends.cpp.runtime import CppCallGraphRuntime
    from flagmega.runtime.hal import builtin_device_hal
    from flagmega.runtime.hal.hexagon.cpp_launcher import HexagonCppLauncher

    hal = builtin_device_hal("hexagon-v81")
    assert hal.runtime_device(torch, "hexagon:0", "hexagon-v81") == "cpu"
    buffers = {}
    allocated = []
    freed = []

    def allocate(size):
        raw = (ctypes.c_ubyte * size)()
        buffer = HexagonBuffer(len(allocated), ctypes.addressof(raw), size)
        buffers[buffer.fd] = raw
        allocated.append(buffer)
        return buffer

    def launch(bindings):
        (source, offset), (output, output_offset), (readonly, _) = bindings
        assert source is output
        assert (offset, output_offset) == (4, 12)
        assert readonly.tensor(torch.int32).tolist() == [7]
        output.tensor(torch.int32)[3:5].copy_(source.tensor(torch.int32)[1:3] + 1)
        return 0, 2, 3.0

    session = SimpleNamespace(
        allocate=allocate, launch=launch, free=freed.append, close=buffers.clear,
    )
    from flagmega.runtime.core.lifecycle import RuntimeState

    runtime = CppCallGraphRuntime.__new__(CppCallGraphRuntime)
    launcher = HexagonCppLauncher(runtime)
    launcher._session = session
    runtime._hal_launcher = launcher
    runtime._runtime_state = RuntimeState.PREPARED
    owner = torch.tensor([0, 11, 12, 0, 0], dtype=torch.int32)
    readonly = torch.tensor([7], dtype=torch.int32)
    runtime._prepare_runtime_arguments = lambda arguments: (*arguments, readonly)

    runtime._launch_prepared((owner[1:3], owner[3:]))
    assert owner.tolist() == [0, 11, 12, 12, 13]
    runtime._launch_prepared((owner[1:3], owner[3:]))
    assert allocated == [freed[0], next(iter(launcher._static_buffers.values())), freed[1]]
    assert runtime.resource_report == {"dsp_us": 2, "host_us": 3.0}
    runtime._release_backend()
    assert not buffers
