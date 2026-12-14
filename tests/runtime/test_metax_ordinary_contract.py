# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The ordinary metax-c550 contract: wave-64 geometry, no residency promise, no
NVIDIA ptxas flag, and a refusal rather than a silent downgrade when an artifact
asks for grid-wide synchronization.

Everything here runs on CPU with fakes. No GPU, no SDK initialisation, and no
claim that a hardware launch works.
"""

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.module import _resource_contract
from flagmega.runtime.nvidia_launch import compilation_options

CODEGEN = {"num_warps": 4}


def test_metax_contract_uses_wave64_geometry():
    contract = _resource_contract(CODEGEN, "metax-c550")
    # wave = 64 lanes, so num_warps=4 describes 256 threads per block.
    assert contract.warp_size == 64
    assert contract.compute_num_warps == 4
    assert contract.compute_num_warps * contract.warp_size == 256


def test_metax_contract_reports_c550_resources():
    contract = _resource_contract(CODEGEN, "metax-c550")
    assert contract.registers_per_thread_limit == 256
    assert contract.register_file_capacity_per_sm == 131072
    assert contract.shared_memory_capacity_bytes == 65536
    assert contract.reports_ptxas_resource_fields is False


def test_metax_ordinary_makes_no_residency_promise():
    """An ordinary launch cannot assume the whole grid is co-resident."""
    contract = _resource_contract(CODEGEN, "metax-c550")
    assert contract.resident_blocks_per_sm == 1
    assert contract.requires_grid_wide_sync is False


def test_metax_refuses_grid_wide_sync_instead_of_downgrading():
    with pytest.raises(RuntimeContractError, match="cooperative launch path is not ported"):
        _resource_contract(CODEGEN, "metax-c550", requires_grid_wide_sync=True)


def test_metax_compilation_options_omit_nvidia_ptx_flag():
    contract = _resource_contract(CODEGEN, "metax-c550")
    options = compilation_options(contract, "metax-c550")
    assert "ptx_options" not in options
    assert "extern_libs" not in options
    assert options["num_warps"] == 4


def test_metax_compilation_options_never_request_cooperative_launch():
    """The ordinary path must not set a cooperative launch option."""
    contract = _resource_contract(CODEGEN, "metax-c550")
    options = compilation_options(contract, "metax-c550")
    assert "launch_cooperative_grid" not in options


def test_metax_strict_fp_contract_still_honoured():
    contract = _resource_contract(CODEGEN, "metax-c550")
    options = compilation_options(contract, "metax-c550", floating_point_contract="strict")
    assert options["enable_fp_fusion"] is False


@pytest.mark.parametrize("value, expected", [("generic", ""), ("basic", "basic")])
def test_maca_pipeline_override_is_target_local(monkeypatch, value, expected):
    monkeypatch.setenv("FLAGMEGA_METAX_PIPELINE", value)
    contract = _resource_contract(CODEGEN, "metax-c550")
    assert compilation_options(contract, "metax-c550")["pipeline"] == expected
    assert "pipeline" not in compilation_options(contract, "amd-gfx1100")


def test_maca_pipeline_default_and_unknown_value(monkeypatch):
    contract = _resource_contract(CODEGEN, "metax-c550")
    monkeypatch.delenv("FLAGMEGA_METAX_PIPELINE", raising=False)
    assert "pipeline" not in compilation_options(contract, "metax-c550")
    monkeypatch.setenv("FLAGMEGA_METAX_PIPELINE", "invalid")
    with pytest.raises(ValueError, match="FLAGMEGA_METAX_PIPELINE"):
        compilation_options(contract, "metax-c550")


def test_nvidia_still_receives_the_ptx_occupancy_flag():
    """The NVIDIA branch must keep --minnctapersm.

    compilation_options imports the NVIDIA distributed backend for extern libs,
    which is absent unless an NVIDIA Triton is installed, so stub only that
    import and let the rest of the function run unmodified.
    """
    triton = pytest.importorskip("triton")
    import sys
    import types

    created = []
    for name in ("triton.backends", "triton.backends.nvidia", "triton.backends.nvidia.distributed"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            created.append(name)
    distributed = sys.modules["triton.backends.nvidia.distributed"]
    had_attr = hasattr(distributed, "Distributed")
    if not had_attr:
        distributed.Distributed = lambda: types.SimpleNamespace(get_extern_libs=lambda: {})
    try:
        contract = _resource_contract(CODEGEN, "nvidia-sm90")
        options = compilation_options(contract, "nvidia-sm90")
        assert options["ptx_options"] == f"--minnctapersm={contract.resident_blocks_per_sm}"
    finally:
        if not had_attr:
            del distributed.Distributed
        for name in created:
            del sys.modules[name]
    assert triton is not None


def test_nvidia_contract_keeps_warp32_default():
    contract = _resource_contract(CODEGEN, "nvidia-sm90")
    assert contract.warp_size == 32


@pytest.mark.parametrize("target", ["amd-gfx1100", "amd-gfx1201", "iluvatar-bi-v150"])
def test_other_backends_still_omit_the_ptx_flag(target):
    contract = _resource_contract(CODEGEN, target)
    assert "ptx_options" not in compilation_options(contract, target)


def test_metax_rejects_diagnostic_resources():
    with pytest.raises(Exception):
        _resource_contract(CODEGEN, "metax-c550", diagnostic_resources=object())
