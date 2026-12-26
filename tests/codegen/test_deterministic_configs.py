# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
import json
import os
import subprocess
import sys

import pytest

from flagmega import ir
from flagmega.contracts.target import ModuleProfile
from flagmega.codegen.cpp import renderer
from flagmega.codegen.cpp.package import cpp_runtime_metadata
from flagmega.abi.native.program_abi import identity
from flagmega.codegen.cpp.program_profile import MODE as CPP_PROGRAM_PROFILE
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, CodegenError
from flagmega.options import CompileOptions
from flagmega.runtime.programs.cpp_programs import verified_cpp_programs
from flagmega.targets.iluvatar.bi_v150.target import IluvatarBiV150Target
from tests.compiler.test_structured_execution_programs import mixed_calls_module


def test_cpp_config_and_package_read_environment_per_call(monkeypatch):
    from flagmega.codegen.cpp import CppCodegenConfig

    knobs = {
        "BLOCK_THREADS": "128", "TILED_DEPTH": "4", "SME": "0", "SME_SLOTS": "6",
        "SME_PAD": "16", "QKV_TILED": "1", "QKV_HOIST": "1", "QKV_PAIR": "0",
        "NARROW_LOADS": "1",
    }
    for name in knobs:
        monkeypatch.delenv(f"FLAGMEGA_CPP_{name}", raising=False)

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value_type = ir.tensor_type("bfloat16", (1, 128))
    x = builder.var("x", value_type, id="x")
    output = builder.call("math.silu", (x,), value_type, id="output")
    builder.function("main", (x,), (output,))
    options = CompileOptions(target="iluvatar-bi-v150", codegen_backend="cpp")
    module = Compiler(options).compile(builder.build(entry="main")).module
    baseline = renderer.describe_cpp_package(module)
    for name, value in knobs.items():
        monkeypatch.setenv(f"FLAGMEGA_CPP_{name}", value)
    explicit = CppCodegenConfig.from_env_or_defaults()
    assert explicit == CppCodegenConfig(
        block_threads=128, tiled_depth=4, use_sme=False, sme_slots=6, sme_pad=16,
        qkv_tiled=True, qkv_hoist=True, qkv_pair=False, narrow_loads=True,
    )
    changed = renderer.describe_cpp_package(module)
    expected = {
        "block_threads": 128, "tiled_depth": 4, "sme": False, "sme_slots": 6, "sme_pad": 16,
        "qkv_tiled": True, "qkv_hoist": True, "qkv_pair": False, "run_load": "load_run_narrow",
    }
    assert {key: changed[key] for key in expected} == expected
    assert changed != baseline
    assert renderer.describe_cpp_package(module, config=CppCodegenConfig()) == baseline
    monkeypatch.setenv("FLAGMEGA_CPP_BLOCK_THREADS", "invalid")
    with pytest.raises(CodegenError, match="must be an integer"):
        renderer.describe_cpp_package(module)
    assert renderer.describe_cpp_package(module, config=explicit) == changed


@pytest.mark.parametrize("profile", [None, CPP_PROGRAM_PROFILE])
def test_serial_cpp_verifies_with_recorded_config(monkeypatch, tmp_path, profile):
    for name in tuple(os.environ):
        if name.startswith("FLAGMEGA_CPP_"):
            monkeypatch.delenv(name)

    module = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="cpp")).compile(mixed_calls_module()).module
    default = renderer.describe_cpp_package(module)
    assert {entry["block_threads"] for entry in default["cpp_programs"]["entries"]} == {128}
    package = renderer.render_cpp_source_package(
        module, tmp_path, config=renderer.CppCodegenConfig(block_threads=256), cpp_operator_profile=profile,
    )
    codegen = json.loads(json.dumps(cpp_runtime_metadata(package)))
    programs = codegen["cpp_programs"]
    assert {entry["block_threads"] for entry in programs["entries"]} == {256}
    assert verified_cpp_programs(codegen, module) == programs
    from flagmega.abi.package.launch_attestation import DIGEST_FIELD, launch_identity

    defaults = {"cpp_programs": default["cpp_programs"]}
    with pytest.raises(ArtifactError, match="manifest differs from authoritative typed TIR"):
        verified_cpp_programs(defaults, module)
    defaults[DIGEST_FIELD] = launch_identity(defaults, module.semantic_hash)
    assert verified_cpp_programs(defaults, module) == default["cpp_programs"]

    monkeypatch.setenv("FLAGMEGA_CPP_BLOCK_THREADS", "invalid")
    assert verified_cpp_programs(codegen, module) == programs

    programs["entries"][0]["block_threads"] = 128
    programs["plan_sha256"] = identity({key: value for key, value in programs.items() if key != "plan_sha256"})
    with pytest.raises(ArtifactError, match="manifest differs from authoritative typed TIR"):
        verified_cpp_programs(codegen, module)


@pytest.mark.parametrize("target_cls", [IluvatarBiV150Target])
def test_iluvatar_config_is_per_compile_and_explicit_config_wins(monkeypatch, target_cls):
    from flagmega.targets import IluvatarTargetConfig

    options = CompileOptions(target="iluvatar-bi-v150", codegen_backend="triton")
    compiler = Compiler(options)
    default = compiler.target.machine.config
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("float32", (1,)), id="x")
    builder.function("main", (x,), (x,))
    module = builder.build(entry="main")

    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE_STAGES", "4")
    monkeypatch.setenv("FLAGMEGA_QKV_BLOCK_N", "16")
    monkeypatch.setenv("FLAGMEGA_QKV_PIPELINE", "1")
    active = compiler.host.create_session(compiler.options, module).target
    assert active.machine.config == IluvatarTargetConfig(4, 16, True)
    assert active.codegen_backend == "triton"
    assert compiler.target.machine.config == default
    model = active.triton_implementation_model
    pipeline_id = "tir.qkv_parallel_linear.packed_gemv_async_smem_pipeline"
    pipeline = next(implementation for implementation in model.implementations if implementation.id == pipeline_id)
    assert pipeline.parameters["num_stages"] == 4
    assert pipeline.parameters["block_n"] == 16
    assert model.preferences["qkv_parallel_linear"][0] == pipeline_id
    explicit = target_cls(config=IluvatarTargetConfig(2, 64, False))
    assert explicit.for_profile(ModuleProfile.from_module(module)) is explicit
    assert explicit.machine.config == IluvatarTargetConfig(2, 64, False)
    supplied_model = target_cls(triton_implementation_model=explicit.triton_implementation_model)
    assert supplied_model.for_profile(ModuleProfile.from_module(module)) is supplied_model
    assert target_cls().for_profile(ModuleProfile.from_module(module)).machine.config == IluvatarTargetConfig(4, 16, True)


def test_import_ignores_invalid_transport_environment():
    probe = subprocess.run(
        [sys.executable, "-c", """
from flagmega.codegen.triton.renderers.quantized.iq4_xs_q8_1 import transport
from flagmega.errors import CodegenError
try:
    transport.Iq4TransportConfig.from_env_or_defaults()
except CodegenError as error:
    assert "TRANSPORT_STAGE" in str(error)
else:
    raise AssertionError("invalid stage was accepted")
"""],
        env={**os.environ, "TRANSPORT_STAGE": "99"}, capture_output=True, text=True,
    )
    assert probe.returncode == 0, probe.stderr
