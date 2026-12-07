# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""metax-c550 device admission needs a MACA torch build, the MACA Triton backend
and a real C550 -- never a device name on its own.

A device-name string is spoofable and says nothing about which torch build is
loaded or which compiler will JIT the artifact, so all three conditions are
required. These tests drive the check with fakes and never initialise a GPU or
an SDK; passing here is NOT evidence that any hardware path works.
"""

import sys
import types

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.module import _validate_artifact_device

C550 = "MetaX C550"


class _FakeCuda:

    def __init__(self, name, capability=(9, 0)):
        self._name = name
        self._capability = capability

    def is_available(self):
        return True

    def get_device_name(self, _device):
        return self._name

    def get_device_capability(self, _device):
        return self._capability

    def get_device_properties(self, _device):
        return types.SimpleNamespace(gcnArchName="gfx1100")


class _FakeTorch:

    def __init__(self, *, maca=None, hip=None, name=C550, capability=(9, 0)):
        self.cuda = _FakeCuda(name, capability)
        self.version = types.SimpleNamespace(maca=maca, hip=hip)

    def device(self, name):
        return name


@pytest.fixture
def maca_driver(monkeypatch):
    """Install a fake triton.runtime.driver whose active backend is selectable."""

    def _install(backend, *, raises=False):
        module = types.ModuleType("triton.runtime.driver")

        class _Target:

            def __init__(self, value):
                self.backend = value

        class _Active:

            def get_current_target(self):
                if raises:
                    raise RuntimeError("driver unavailable")
                return _Target(backend)

        module.driver = types.SimpleNamespace(active=_Active())
        parent = types.ModuleType("triton.runtime")
        parent.driver = module
        root = sys.modules.get("triton") or types.ModuleType("triton")
        monkeypatch.setitem(sys.modules, "triton", root)
        monkeypatch.setitem(sys.modules, "triton.runtime", parent)
        monkeypatch.setitem(sys.modules, "triton.runtime.driver", module)
        return module

    return _install


def test_metax_accepts_maca_torch_maca_backend_and_c550(maca_driver):
    maca_driver("maca")
    _validate_artifact_device(_FakeTorch(maca="3.9.0"), "cuda:0", "metax-c550")


def test_metax_rejects_non_maca_torch_build(maca_driver):
    maca_driver("maca")
    with pytest.raises(RuntimeContractError, match="MetaX .MACA. PyTorch build"):
        _validate_artifact_device(_FakeTorch(maca=None), "cuda:0", "metax-c550")


def test_metax_rejects_wrong_triton_backend(maca_driver):
    maca_driver("cuda")
    with pytest.raises(RuntimeContractError, match="requires the MACA Triton backend"):
        _validate_artifact_device(_FakeTorch(maca="3.9.0"), "cuda:0", "metax-c550")


def test_metax_rejects_unqueryable_driver(maca_driver):
    maca_driver("maca", raises=True)
    with pytest.raises(RuntimeContractError, match="could not query the active Triton driver"):
        _validate_artifact_device(_FakeTorch(maca="3.9.0"), "cuda:0", "metax-c550")


def test_metax_rejects_other_metax_device_name(maca_driver):
    maca_driver("maca")
    with pytest.raises(RuntimeContractError, match="requires a MetaX C550 device"):
        _validate_artifact_device(_FakeTorch(maca="3.9.0", name="MetaX C500"), "cuda:0", "metax-c550")


def test_metax_name_alone_is_not_enough(maca_driver):
    """The decisive case: a C550 name with a CUDA torch build and CUDA backend."""
    maca_driver("cuda")
    with pytest.raises(RuntimeContractError):
        _validate_artifact_device(_FakeTorch(maca=None, name=C550), "cuda:0", "metax-c550")


def test_metax_requires_a_cuda_namespace_device(maca_driver):
    maca_driver("maca")
    with pytest.raises(RuntimeContractError, match="CUDA-compatible device"):
        _validate_artifact_device(_FakeTorch(maca="3.9.0"), "cpu", "metax-c550")


def test_nvidia_baseline_is_unaffected():
    _validate_artifact_device(_FakeTorch(name="NVIDIA H100", capability=(9, 0)), "cuda:0", "nvidia-sm90")
    with pytest.raises(RuntimeContractError, match="requires capability"):
        _validate_artifact_device(_FakeTorch(name="NVIDIA A100", capability=(8, 0)), "cuda:0", "nvidia-sm90")


def test_amd_baseline_is_unaffected():
    _validate_artifact_device(_FakeTorch(hip="6.0", name="AMD"), "cuda:0", "amd-gfx1100")
    with pytest.raises(RuntimeContractError, match="ROCm/HIP torch build"):
        _validate_artifact_device(_FakeTorch(hip=None, name="AMD"), "cuda:0", "amd-gfx1100")


def test_unknown_target_still_rejected():
    with pytest.raises(RuntimeContractError, match="Unsupported executable FlagMega target"):
        _validate_artifact_device(_FakeTorch(name="whatever"), "cuda:0", "metax-c999")
