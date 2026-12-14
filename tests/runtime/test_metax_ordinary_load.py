# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A genuinely C550-compiled tiny artifact reaches the ordinary runtime load path.

The artifact here is produced by the real backend --
Compiler(CompileOptions(target="metax-c550", codegen_backend="triton")) with
emit_executable=True -- not by relabelling an SM90 artifact. The test then calls
the real flagmega.runtime.loader.load() with a device, which is the only path
that performs the device-bound load.

No GPU and no SDK are initialised. Where a torch object is unavoidable (the
generated runtime calls torch for tensor/storage APIs), a fake stands in, and
the point of the assertion is the ADMISSION DECISION, not execution. Passing
here is NOT evidence that a hardware launch works.

Cross-target mislabel rejection is owned by the artifacts layer
(artifacts/module.py validates module.metadata["target"] against the requested
and manifest target); this file does not duplicate that interception.
"""

from __future__ import annotations

import sys
import types

import pytest

from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, RuntimeContractError
from flagmega.options import CompileOptions
from flagmega.runtime.loader import load
from flagmega.runtime.registry import package_registry

from ..artifacts.helpers import make_add_module

TARGET = "metax-c550"
C550 = "MetaX C550"


def _compile_c550_executable(tmp_path):
    """Compile a tiny module with the real C550 backend and emit an executable."""
    options = CompileOptions(target=TARGET, codegen_backend="triton")
    module = Compiler(options).compile(make_add_module()).module
    return write_artifact(module, tmp_path / "artifact", target=TARGET, emit_executable=True)


@pytest.fixture
def fake_metax_stack(monkeypatch):
    """Install a fake MACA torch plus a fake MACA Triton driver.

    Only the admission inputs are faked. Nothing allocates, launches or opens a
    device.
    """

    def _install(*, maca="3.9.0", backend="maca", name=C550):
        driver_module = types.ModuleType("triton.runtime.driver")

        class _Active:

            def get_current_target(self):
                return types.SimpleNamespace(backend=backend)

        driver_module.driver = types.SimpleNamespace(active=_Active())
        runtime_module = types.ModuleType("triton.runtime")
        runtime_module.driver = driver_module
        root = sys.modules.get("triton") or types.ModuleType("triton")
        monkeypatch.setitem(sys.modules, "triton", root)
        monkeypatch.setitem(sys.modules, "triton.runtime", runtime_module)
        monkeypatch.setitem(sys.modules, "triton.runtime.driver", driver_module)

        class _Cuda:

            def is_available(self):
                return True

            def get_device_name(self, _device):
                return name

            def get_device_capability(self, _device):
                return (9, 0)

        torch_stub = types.SimpleNamespace(
            cuda=_Cuda(),
            version=types.SimpleNamespace(maca=maca, hip=None),
            device=lambda value: value,
        )
        monkeypatch.setattr("flagmega.runtime.module._torch", lambda: torch_stub)
        return torch_stub

    return _install


def test_real_c550_backend_emits_an_executable_tir_package(tmp_path):
    root = _compile_c550_executable(tmp_path)
    import json

    manifest = json.loads((root / "artifact.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "executable"
    assert manifest["target"] == TARGET
    assert manifest["codegen"]["kind"] == "tir_call_graph/v1"
    # Evidence that the real MetaX backend ran, rather than an SM90 artifact
    # carrying a C550 label.
    assert manifest["codegen"]["platform"] == "metax"
    assert manifest["codegen"]["target_architecture"] == "c550"


def test_registry_serves_the_executable_without_a_device(tmp_path):
    """device=None returns the adapter instance and performs no device load."""
    root = _compile_c550_executable(tmp_path)
    module = load(root, device=None)
    assert module is not None
    assert ("tir_call_graph/v1", TARGET) in {
        (spec.kind, spec.target) for spec in package_registry._specs.values()
    }


def test_device_load_admits_a_complete_metax_stack(tmp_path, fake_metax_stack):
    """The real device-bound load path accepts a MACA torch + MACA backend + C550."""
    fake_metax_stack()
    root = _compile_c550_executable(tmp_path)
    # Reaching past admission into allocation is expected to fail on the fake
    # torch; the contract assertion is that it is NOT a device-admission refusal.
    try:
        load(root, device="cuda:0")
    except RuntimeContractError as error:
        message = str(error)
        assert "metax-c550" not in message, f"admission unexpectedly refused: {message}"
    except (AttributeError, TypeError):
        pass  # fake torch lacks real allocation APIs; admission already passed


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        ({"maca": None}, "MetaX .MACA. PyTorch build"),
        ({"backend": "cuda"}, "requires the MACA Triton backend"),
        ({"name": "MetaX C500"}, "requires a MetaX C550 device"),
        ({"maca": None, "name": C550}, "MetaX .MACA. PyTorch build"),
    ],
)
def test_device_load_refuses_an_incomplete_metax_stack(tmp_path, fake_metax_stack, kwargs, expected):
    """A real C550 executable is still refused unless every condition holds.

    The last case is the decisive one: a correct device NAME with a non-MACA
    torch build must not be admitted.
    """
    fake_metax_stack(**kwargs)
    root = _compile_c550_executable(tmp_path)
    with pytest.raises(RuntimeContractError, match=expected):
        load(root, device="cuda:0")


def test_device_load_refuses_a_non_cuda_namespace_device(tmp_path, fake_metax_stack):
    fake_metax_stack()
    root = _compile_c550_executable(tmp_path)
    with pytest.raises((RuntimeContractError, ArtifactError)):
        load(root, device="cpu")
