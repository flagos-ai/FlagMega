# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""metax-c550 is a registered ordinary runtime target.

Registry wiring only. The real device-bound load of a genuinely C550-compiled
executable lives in test_metax_ordinary_load.py. No GPU is touched and no SDK is
initialised; a pass here is NOT evidence that any hardware path works.
"""

from __future__ import annotations

import pytest

from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler import Compiler
from flagmega.options import CompileOptions
from flagmega.errors import ArtifactError
from flagmega.runtime.registry import package_registry

from ..artifacts.helpers import make_add_module

ORDINARY_TARGET = "metax-c550"


def _specs():
    return {(spec.kind, spec.target) for spec in package_registry._specs.values()}


def test_metax_ordinary_tir_adapter_is_registered():
    import flagmega.runtime.loader  # noqa: F401  (registration happens on import)

    assert ("tir_call_graph/v1", ORDINARY_TARGET) in _specs()


def test_metax_cpp_adapter_is_not_registered():
    """This tree has no create_cpp_tir_runtime, so the C++ kind must stay absent
    rather than resolve to the Python adapter."""
    import flagmega.runtime.loader  # noqa: F401

    assert ("tir_call_graph_cpp/v1", ORDINARY_TARGET) not in _specs()


def test_registry_resolves_the_metax_ordinary_adapter():
    import flagmega.runtime.loader  # noqa: F401

    spec = package_registry.resolve("tir_call_graph/v1", ORDINARY_TARGET)
    assert spec.target == ORDINARY_TARGET


def test_registry_still_fails_closed_for_an_unknown_metax_part():
    import flagmega.runtime.loader  # noqa: F401

    with pytest.raises(ArtifactError, match="no adapter for package"):
        package_registry.resolve("tir_call_graph/v1", "metax-c999")


def test_other_targets_are_still_registered():
    import flagmega.runtime.loader  # noqa: F401

    specs = _specs()
    for target in ("nvidia-sm90", "nvidia-sm89", "nvidia-sm120", "amd-gfx1100", "amd-gfx1201",
                   "iluvatar-bi-v150"):
        assert ("tir_call_graph/v1", target) in specs


def test_metax_artifact_load_does_not_import_a_device_sdk(tmp_path):
    """Reading a real C550 executable must not pull in torch.

    The audit established that the runtime imports torch lazily through
    _torch(); this guards that property so a CPU-only consumer can inspect an
    artifact. The artifact is compiled by the real C550 backend, not relabelled.
    """
    import sys

    options = CompileOptions(target=ORDINARY_TARGET, codegen_backend="triton")
    module = Compiler(options).compile(make_add_module()).module
    root = write_artifact(module, tmp_path / "artifact", target=ORDINARY_TARGET,
                          emit_executable=True)

    before = {name for name in sys.modules if name == "torch" or name.startswith("torch.")}
    manifest, loaded = load_artifact(root)
    after = {name for name in sys.modules if name == "torch" or name.startswith("torch.")}
    assert after == before
    assert manifest["codegen"]["platform"] == "metax"
    assert loaded.semantic_hash == module.semantic_hash
