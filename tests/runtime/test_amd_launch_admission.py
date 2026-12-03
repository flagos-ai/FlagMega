# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""RDNA grid-barrier launches keep HIP's cooperative admission when it admits
the grid and fall back to a proven-resident ordinary launch only when HIP's
64 KiB-per-WGP LDS estimate rejects a grid that fits the 128 KiB WGP."""

from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime import amd_launch
from flagmega.runtime.amd_launch import RDNA_LDS_BYTES_PER_WGP, rdna_resident_launch

torch = pytest.importorskip("torch")


def _compiled(shared, *, cooperative=True, warps=4):
    metadata = SimpleNamespace(launch_cooperative_grid=cooperative, num_ctas=1, num_warps=warps, warp_size=32,
                               shared=shared)
    return SimpleNamespace(metadata=metadata, function=0x1234)


def _hip(register_blocks, lds_budget=64 * 1024):
    # HIP's estimate: register/wave-limited blocks, further capped by a 64 KiB LDS budget per WGP.
    def occupancy(function, threads, shared):
        assert function == 0x1234 and threads == 128
        return register_blocks if shared == 0 else min(register_blocks, lds_budget // shared)
    return occupancy


@pytest.fixture
def rdna(monkeypatch):
    def device(wgps, arch):
        monkeypatch.setattr(torch.version, "hip", "7.2", raising=False)
        monkeypatch.setattr(torch.cuda, "get_device_properties",
                            lambda _device: SimpleNamespace(gcnArchName=f"{arch}:sramecc-:xnack-",
                                                            multi_processor_count=wgps))
    return device


def test_hip_admission_is_kept_when_it_admits_the_grid(rdna):
    rdna(48, "gfx1100")
    admission = rdna_resident_launch(_compiled(8192), (192, 1, 1), 0, occupancy=_hip(5))
    assert not admission.ordinary_launch
    assert admission.report["launch_admission"] == "hip-cooperative"


@pytest.mark.parametrize("wgps,arch,grid", [(48, "gfx1100", 192), (32, "gfx1201", 128)])
def test_resident_grid_rejected_by_hip_launches_ordinarily(rdna, wgps, arch, grid):
    # The Qwen3.8-27B IQ4 megakernel: 26,688 LDS bytes, 5 blocks per WGP by registers.
    rdna(wgps, arch)
    admission = rdna_resident_launch(_compiled(26688), (grid, 1, 1), 0, occupancy=_hip(5))
    assert admission.ordinary_launch
    assert admission.hip_blocks_per_wgp == 2
    assert admission.resident_blocks_per_wgp == RDNA_LDS_BYTES_PER_WGP // 26688 == 4
    assert admission.report["launch_admission"] == "rdna-resident"


def test_a_grid_that_does_not_fit_is_rejected(rdna):
    rdna(48, "gfx1100")
    with pytest.raises(RuntimeContractError, match="only 4 per WGP"):
        rdna_resident_launch(_compiled(26688), (240, 1, 1), 0, occupancy=_hip(5))
    with pytest.raises(RuntimeContractError, match="only 3 per WGP"):
        rdna_resident_launch(_compiled(8192), (192, 1, 1), 0, occupancy=_hip(3, lds_budget=8192))


def test_only_cooperative_kernels_on_rdna_are_considered(rdna):
    rdna(48, "gfx1100")
    assert rdna_resident_launch(_compiled(26688, cooperative=False), (192, 1, 1), 0, occupancy=_hip(5)) is None
    rdna(304, "gfx950")
    assert rdna_resident_launch(_compiled(26688), (192, 1, 1), 0, occupancy=_hip(5)) is None


def test_hip_occupancy_query_is_the_default():
    assert rdna_resident_launch.__kwdefaults__["occupancy"] is amd_launch._hip_occupancy
