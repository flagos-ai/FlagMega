# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated regression tests for CUDA stream unwrapping in PreparedKernel._launch."""

from __future__ import annotations

import sys
import types

from flagmega.abi.memory.resources import ResourceContract
from flagmega.runtime.backends.triton.prepared import PreparedKernel


class _FakeCudaStream:
    def __init__(self, handle: int) -> None:
        self.cuda_stream = handle


class _FakeCompiledKernel:
    name = "fake_kernel"
    n_regs = 32
    is_direct_cubin = False
    metadata = types.SimpleNamespace(
        shared=0,
        static_shared=0,
        global_scratch_size=0,
        global_scratch_align=1,
        num_warps=4,
    )

    def launch_metadata(self, grid, stream, *arguments):
        return {}


def test_prepared_kernel_launch_unwraps_cuda_stream(monkeypatch) -> None:
    recorded: dict[str, object] = {}

    def _fake_launcher(grid_x, grid_y, grid_z, stream, function, metadata, enter, exit_, *args):
        recorded["stream"] = stream
        recorded["grid"] = (grid_x, grid_y, grid_z)

    fake_triton = types.ModuleType("triton")
    fake_triton.knobs = types.SimpleNamespace(
        runtime=types.SimpleNamespace(launch_enter_hook=None, launch_exit_hook=None),
    )
    fake_runtime = types.ModuleType("triton.runtime")
    fake_runtime._allocation = types.SimpleNamespace(
        NullAllocator=object,
        _allocator=types.SimpleNamespace(get=lambda: None),
    )
    fake_dist = types.ModuleType("triton.runtime._distributed")

    class _FakeDistCtx:
        is_lite_mode = False

    fake_dist.DistributedRtContext = _FakeDistCtx
    monkeypatch.setitem(sys.modules, "triton", fake_triton)
    monkeypatch.setitem(sys.modules, "triton.runtime", fake_runtime)
    monkeypatch.setitem(sys.modules, "triton.runtime._distributed", fake_dist)

    kernel = object.__new__(PreparedKernel)
    kernel.compiled_kernel = _FakeCompiledKernel()
    kernel.compiled_kernel.function = 0x1234
    kernel.compiled_kernel.packed_metadata = ()
    kernel._arguments = (1,)
    kernel._dynamic_indices = ()
    kernel._pointer_alignments = {}
    kernel.grid = (1, 1, 1)
    kernel.contract = ResourceContract(
        compute_num_warps=4,
        resident_blocks_per_sm=1,
        uses_gpu_occupancy=False,
        requires_grid_wide_sync=False,
    )
    kernel._global_scratch = None
    kernel._scratch_stream = None
    kernel._direct_session = None
    kernel._launch_admission = None
    kernel._launcher = _fake_launcher
    kernel._allocation_device = None

    kernel._launch((1,), stream=_FakeCudaStream(0xCAFEBABE))
    assert recorded["stream"] == 0xCAFEBABE
    assert recorded["grid"] == (1, 1, 1)
