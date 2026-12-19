# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from flagmega import ir
from flagmega.cli import main
from flagmega.codegen.cpp.build import toolchain_available
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.targets import get_target

TARGET = "espressif-esp32p4"


def test_esp32p4_target_registry():
    target = get_target(TARGET)
    assert target.codegen_backend == "cpp"
    assert target.codegen_platform == "espressif"
    assert target.codegen_architecture == "esp32p4"
    assert target.capability.warp_size == target.capability.max_threads_per_block == 1
    assert not target.pre_post_ops_rules()


def test_elu_reference():
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tensor = ir.tensor_type("float32", (1, 4))
    x = builder.var("x", tensor, id="x")
    y = builder.call("nn.elu", (x,), tensor, id="y")
    builder.function("main", (x,), (y,))
    module = ir.verify_module(builder.build(entry="main"))
    sample = torch.tensor([[-4.0, -0.25, 0.0, 2.0]])
    (result,) = TorchEvaluator(DictWeightResolver({})).run(module, {"x": sample})
    torch.testing.assert_close(result, torch.nn.functional.elu(sample))


def test_esp32p4_artifact_with_materialized_rdata(tmp_path, monkeypatch):
    if not toolchain_available(TARGET):
        pytest.skip("ESP32-P4 C++ and bFLT toolchains are unavailable")
    monkeypatch.delenv("ESP32P4_ISA", raising=False)
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    vector = ir.tensor_type("float32", (1, 3))
    matrix = ir.tensor_type("float32", (3, 3))
    x = builder.var("x", vector, id="x")
    obs = builder.var("obs", vector, id="obs")
    w = builder.weight("w", matrix, source="safetensors", key="w", id="w")
    b = builder.weight("b", vector, source="safetensors", key="b", id="b")
    attrs = ir.get_definition("math.matmul").normalize_attrs({"transpose_b": True})
    mul = builder.call("math.matmul", (x, w), vector, id="mul", attrs=attrs)
    add = builder.call("math.add", (mul, b), vector, id="add")
    elu = builder.call("nn.elu", (add,), vector, id="elu")
    concat = builder.call("tensors.concat", (elu, obs), ir.tensor_type("float32", (1, 6)),
                          id="concat", attrs={"axis": -1})
    builder.function("main", (x, obs), (concat,))
    imported = tmp_path / "imported.py"
    ir.emit_module(builder.build(entry="main"), imported)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    save_file({"w": torch.eye(3), "b": torch.tensor([[1.0, -2.0, 3.0]])}, checkpoint / "model.safetensors")
    artifact = tmp_path / "artifact"
    assert main([
        "compile", "--input", str(imported), "--checkpoint", str(checkpoint), "--target", TARGET,
        "--emit-executable", "--output", str(artifact), "--json",
    ]) == 0
    assert main(["artifact", "verify", str(artifact), "--json"]) == 0
    manifest = json.loads((artifact / "artifact.json").read_text())
    codegen = manifest["codegen"]
    assert codegen["block_threads"] == 1
    assert codegen["native_runner"]["operators"] == ["mul", "add", "elu", "concat"]
    assert codegen["build_provenance"]["isa"] == "rv32imac_zicsr_zifencei"
    assert (artifact / codegen["library"]).read_bytes().startswith(b"bFLT")
    source = (artifact / codegen["source"]).read_text()
    assert "flagmega_launch_profiled" in source
    assert "expf(lhs_value)" in source
    index = json.loads((artifact / "assets/rdata.index.json").read_text())
    image = (artifact / "assets/rdata.bin").read_bytes()
    assert index["digest_kind"] == "sha256"
    assert struct.pack("<3f", 1.0, -2.0, 3.0) in image

    # The launch attestation also binds the runner's allocation and operator table.
    codegen["native_runner"]["operators"].reverse()
    (artifact / "artifact.json").write_text(json.dumps(manifest))
    assert main(["artifact", "verify", str(artifact), "--json"]) == 50
