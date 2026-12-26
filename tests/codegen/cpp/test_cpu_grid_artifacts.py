# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import concurrent.futures
import ctypes
from dataclasses import replace
import json
import os
import subprocess
import sys
import pytest
from flagmega import ir as fm
from flagmega.codegen.cpp import describe_cpp_package
from flagmega.errors import ArtifactError
from flagmega.evaluator import (
    DictWeightResolver,
    TorchEvaluator,
)
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.rules.neutral import decompose_rms_norm_rule
from flagmega.runtime import load
from tests.codegen.cpp.test_cpu_artifact_runtime import torch as torch
from tests.codegen.cpp.test_cpu_artifact_runtime import pytestmark as pytestmark
from tests.codegen.cpp.test_cpu_artifact_runtime import TARGET as TARGET
from tests.codegen.cpp.test_cpu_artifact_runtime import _compile, _write, _add_module


def test_cpu_diagnostic_pools_use_binding_names_and_sizes():
    from flagmega.codegen.cpp.renderer import _cpu_diagnostic_pools

    descriptor = {
        "signature_arguments": (
            "value",
            "block_local_data",
            "rdata",
            "output",
            "workspace",
        ),
        "runtime_binding": {
            "pools": (
                {"name": "block_local_data", "nbytes": 96},
                {"name": "rdata", "nbytes": 128},
                {"name": "workspace", "nbytes": 64},
            )
        },
    }
    assert _cpu_diagnostic_pools(descriptor) == {
        "block_local_data": {"argument_index": 1, "nbytes": 96},
        "workspace": {"argument_index": 4, "nbytes": 64},
    }
    assert _cpu_diagnostic_pools(describe_cpp_package(_compile(_add_module()))) == {}


def test_cpu_add_artifact_reloads_and_rejects_a_reduced_team(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "add")
    manifest = json.loads((artifact / "artifact.json").read_text("utf-8"))
    codegen = manifest["codegen"]
    assert codegen["cpu_execution"] == {
        "schema": "flagmega.cpu-execution/v1",
        "execution_policy": "emulated-grid/v1",
        "worker_count": 0,
        "target_architecture": "aarch64",
        "required_isa": [],
        "arch_flag": "-march=armv8-a",
        "compiler_family": "clang" if "clang" in codegen["build_provenance"]["compiler"]["version"].lower() else "gcc",
        "fp_contract": "off",
        "bf16_dot": "neon-fmla",
    }
    assert "-ffp-contract=off" in codegen["build_provenance"]["argv"]
    assert "-DFTT_CPU_DOT_RNO" not in codegen["build_provenance"]["argv"]
    assert "-march=armv8-a" in codegen["build_provenance"]["argv"]
    assert len(codegen["codegen_content_sha256"]) == 64
    signature = codegen["runtime_binding"]["signature"]
    library = ctypes.CDLL(str(artifact / "libflagmega_generated.so"))
    library.flagmega_argument_count.restype = ctypes.c_int
    library.flagmega_abi_version.restype = ctypes.c_int
    library.flagmega_execution_policy.restype = ctypes.c_char_p
    library.flagmega_worker_count.restype = ctypes.c_int
    assert library.flagmega_argument_count() == len(signature)
    assert library.flagmega_abi_version() == 1
    assert library.flagmega_execution_policy() == b"emulated-grid/v1"
    assert library.flagmega_worker_count() == 0

    runtime = load(artifact, device="cpu")
    try:
        lhs = torch.randn((3, 17), dtype=torch.bfloat16)
        rhs = torch.randn((3, 17), dtype=torch.bfloat16)
        for _ in range(3):
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            runtime.prepare(lhs, rhs, output=output)
            runtime.run_into(output, lhs, rhs)
            assert torch.equal(output, lhs + rhs)
            lhs = lhs.float().mul(-0.5).bfloat16()
    finally:
        runtime.close()

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
lhs = torch.ones((3, 17), dtype=torch.bfloat16)
rhs = torch.full((3, 17), 2, dtype=torch.bfloat16)
runtime.prepare(lhs, rhs)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run(lhs, rhs)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced OpenMP team entered the kernel")
    else:
        assert torch.equal(runtime.run(lhs, rhs), lhs + rhs)
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True,
        env=os.environ.copy(),
        timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        timeout=30,
    )


def test_cpu_reference_dot_model_selects_the_round_to_odd_build(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_DOT_MODEL", "rno")
    artifact = _write(_compile(_add_module()), tmp_path / "rno-add")
    codegen = json.loads((artifact / "artifact.json").read_text("utf-8"))["codegen"]
    assert codegen["cpu_execution"]["bf16_dot"] == "neon-rno"
    assert codegen["cpu_execution"]["required_isa"] == []
    assert "-DFTT_CPU_DOT_RNO" in codegen["build_provenance"]["argv"]


def test_cpu_sve_artifact_contract_and_content_hash(tmp_path, monkeypatch):
    monkeypatch.setenv("FLAGMEGA_CPU_ARCH_FLAG", "-march=armv9.2-a+sve2+bf16")
    artifact = _write(_compile(_add_module()), tmp_path / "sve-add")
    manifest_path = artifact / "artifact.json"
    manifest = json.loads(manifest_path.read_text("utf-8"))
    contract = manifest["codegen"]["cpu_execution"]
    assert contract["required_isa"] == ["sve2", "svebf16"]
    assert contract["arch_flag"] == "-march=armv9.2-a+sve2+bf16"
    assert contract["bf16_dot"] in ("neon-fmla", "sve-bfdot")

    runtime = load(artifact, device="cpu")
    try:
        lhs = torch.ones((3, 17), dtype=torch.bfloat16)
        rhs = torch.full((3, 17), 2, dtype=torch.bfloat16)
        runtime.prepare(lhs, rhs)
        assert torch.equal(runtime.run(lhs, rhs), lhs + rhs)
    finally:
        runtime.close()

    manifest["codegen"]["cpu_execution"]["required_isa"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    from flagmega.artifacts import load_artifact

    with pytest.raises(ArtifactError, match="content hash"):
        load_artifact(artifact)

    manifest["codegen"]["cpu_execution"]["required_isa"] = ["sve2", "svebf16"]
    del manifest["codegen"]["codegen_content_sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="requires a codegen content hash"):
        load_artifact(artifact)


def test_cpu_add_artifact_serializes_concurrent_shared_library_launches(tmp_path):
    artifact = _write(_compile(_add_module()), tmp_path / "concurrent-add")

    def execute(worker):
        runtime = load(artifact, device="cpu")
        try:
            lhs = torch.full((3, 17), worker + 1, dtype=torch.bfloat16)
            rhs = torch.full((3, 17), worker + 2, dtype=torch.bfloat16)
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            for _ in range(3):
                runtime.prepare(lhs, rhs, output=output)
                runtime.run_into(output, lhs, rhs)
                assert torch.equal(output, lhs + rhs)
                lhs = output.clone()
        finally:
            runtime.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(execute, range(4)))


def _weighted_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (2, 9))
            value = self.input("value", kind, id="value")
            weight = self.weight(
                "weight", kind, source="memory", key="weight", id="weight"
            )
            output = fm.F.math.mul(value, weight, name="output")
            self.function("main", (value,), (output,))

    return Graph().build()


def _checkpoint(weight):
    return MemoryCheckpoint(
        {},
        {
            "weight": TensorInfo(
                "weight", fm.DType.BFLOAT16, tuple(weight.shape), "memory"
            )
        },
        {"weight": weight},
    )


def test_cpu_rdata_weight_survives_reload_and_tamper_is_rejected(tmp_path):
    weight = torch.randn((2, 9), dtype=torch.bfloat16)
    checkpoint = _checkpoint(weight)
    artifact = _write(
        _compile(_weighted_module()), tmp_path / "weighted", checkpoint=checkpoint
    )
    runtime = load(artifact, device="cpu")
    try:
        assert tuple(runtime._pool_values) == ("rdata",)
        value = torch.randn((2, 9), dtype=torch.bfloat16)
        runtime.prepare(value)
        assert torch.equal(runtime.run(value), value * weight)
        manifest = runtime.manifest
        assert [
            item["name"] for item in manifest["codegen"]["runtime_binding"]["arguments"]
        ] == ["value", "output"]
    finally:
        runtime.close()

    reloaded = load(artifact, device="cpu")
    try:
        value = torch.randn((2, 9), dtype=torch.bfloat16)
        reloaded.prepare(value)
        assert torch.equal(reloaded.run(value), value * weight)
    finally:
        reloaded.close()

    image = artifact / "assets" / "rdata.bin"
    original = image.read_bytes()
    image.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    with pytest.raises(ArtifactError):
        load(artifact, device="cpu")


def _rms_modules(shape):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", shape), id="value"
            )
            weight = self.weight(
                "weight",
                fm.tensor_type("bfloat16", (shape[-1],)),
                source="memory",
                key="weight",
                id="weight",
            )
            output = fm.F.nn.rms_norm(
                value,
                weight,
                epsilon=1e-6,
                weight_bias=0.0,
                name="output",
            )
            self.function("main", (value,), (output,))

    original = Graph().build()
    decomposed = DataflowPass(
        "Decompose", (decompose_rms_norm_rule(),)
    ).run(original)
    explicit = replace(
        decomposed,
        nodes=tuple(
            replace(node, attrs={**node.attrs, "math_mode": "accurate"})
            if node.op == "nn.norm_apply"
            else node
            for node in decomposed.nodes
        ),
    )
    return original, explicit


@pytest.mark.parametrize("stats_storage", ["block_local_data", "workspace"])
@pytest.mark.parametrize("shape", [(2, 128), (2, 130), (3, 17)])
def test_cpu_rms_norm_uses_reduce_runtime_pool_and_rdata(tmp_path, shape, stats_storage):
    original, explicit = _rms_modules(shape)
    compiled = _compile(explicit, block_local=stats_storage == "block_local_data")
    descriptor = describe_cpp_package(compiled)
    norm_calls = [
        (call["family"], call["variant"])
        for call in descriptor["render_calls"]
        if call["family"] in {"norm_stats", "norm_apply"}
    ]
    assert norm_calls == [("norm_stats", "local"), ("norm_apply", "local")]

    plan = fm.verify_buffer_plan(compiled)
    weight_buffers = [
        buffer
        for buffer in plan.buffers
        if buffer.storage == "rdata"
        and compiled.node_map[buffer.source_node or buffer.id].attrs.get("name") == "weight"
    ]
    assert len(weight_buffers) == 1
    assert weight_buffers[0].storage == "rdata"
    stats_buffer = plan.buffer_map["output.decomposed.stats"]
    assert stats_buffer.dtype == fm.DType.FLOAT32
    assert stats_buffer.storage == stats_storage
    stats_pool = next(
        pool
        for pool in descriptor["runtime_binding"]["pools"]
        if pool["storage"] == stats_buffer.storage
    )
    assert stats_pool["nbytes"] > 0

    weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    artifact = _write(compiled, tmp_path / "rms", checkpoint=_checkpoint(weight))
    evaluator = TorchEvaluator(DictWeightResolver({"weight": weight}))
    runtime = load(artifact, device="cpu")
    try:
        base = torch.linspace(
            -2.0,
            2.0,
            steps=shape[0] * shape[1],
            dtype=torch.float32,
        ).reshape(shape).bfloat16()
        for scale in (1.0, 2.0, 0.25):
            value = base.float().mul(scale).bfloat16()
            output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
            runtime._pool_values[stats_pool["name"]].fill_(0xA5)
            runtime.prepare(value, output=output)
            runtime.run_into(output, value)
            expected = evaluator.run(original, {"value": value})[0]
            torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
            stats = runtime.diagnostic_memory_pools()[stats_buffer.storage][
                "output.decomposed.stats"
            ]
            expected_stats = value.float().square().sum(dim=-1)
            torch.testing.assert_close(
                stats.float().reshape(-1)[: shape[0]],
                expected_stats,
                atol=2e-4,
                rtol=2e-5,
            )
    finally:
        runtime.close()

    runtime = load(artifact, device="cpu")
    try:
        value = torch.randn(shape, dtype=torch.bfloat16)
        expected = evaluator.run(original, {"value": value})[0]
        runtime.prepare(value)
        torch.testing.assert_close(
            runtime.run(value), expected, atol=0.02, rtol=0.02
        )
    finally:
        runtime.close()
