# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Template counter slots are default-off and reach only the calls of the
families a registry names (and the functions that lead to them)."""

from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
import json

import pytest

from flagmega.compiler.core.codegen.triton import tir_package
from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry

pytest.importorskip("torch")


def _artifact(tmp_path, name, build):
    from flagmega import CompileOptions, Compiler
    from flagmega.artifacts import write_artifact
    from flagmega.compiler.core.codegen.triton.tests.test_amd_uniform_parameters import _projection_module
    from flagmega.compiler.core.codegen.triton.tests.test_generic_elementwise_package import _module

    module = _projection_module() if build == "projection" else _module("math.add")
    target = "amd-gfx1201"
    final = Compiler(CompileOptions(target=target)).compile(module).module
    path = write_artifact(final, tmp_path / name, target=target, emit_executable=True)
    return read_program_sources(path), json.loads((path / "artifact.json").read_text())


def _counting(slots, families):
    class Counting(TritonTemplateRegistry):

        def counter_slots(self, platform, architecture):
            return slots

        def counter_families(self, platform, architecture):
            return frozenset(families)

    return Counting


@pytest.mark.parametrize("build", ("add", "projection"))
def test_default_registry_threads_and_records_no_counters(tmp_path, build):
    source, artifact = _artifact(tmp_path, "default", build)
    assert "_flagmega_counters" not in source
    assert "counter_slots" not in json.dumps(artifact)


def test_counters_reach_only_the_requested_family(tmp_path, monkeypatch):
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", _counting(2, {"elementwise"}))
    source, artifact = _artifact(tmp_path, "projection", "projection")
    text = json.dumps(artifact)
    assert '"counter_slots": 2' in text and '"counter_slot_argument": "_flagmega_counters"' in text
    definitions = [line for line in source.splitlines() if line.startswith("def _flagmega_main_call_")]
    assert any("_activated_vectorized_compute(" in line and "_flagmega_counters" in line for line in definitions)
    assert any("_projection(" in line and "_flagmega_counters" not in line for line in definitions)


def test_a_module_without_counter_users_allocates_none(tmp_path, monkeypatch):
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", _counting(1, {"gdn_convolution"}))
    source, artifact = _artifact(tmp_path, "projection", "projection")
    assert "_flagmega_counters" not in source and "counter_slots" not in json.dumps(artifact)


def test_negative_counter_request_is_rejected(tmp_path, monkeypatch):
    from flagmega.errors import CodegenError
    monkeypatch.setattr(tir_package, "TritonTemplateRegistry", _counting(-1, {"elementwise"}))
    with pytest.raises(CodegenError, match="negative number of counters"):
        _artifact(tmp_path, "negative", "add")
