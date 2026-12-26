# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
import os
import subprocess
import sys
import pytest
from flagmega import ir as fm
from flagmega.abi.native.cpu_policy import default_cpu_worker_count
from flagmega.codegen.cpp import describe_cpp_package
from flagmega.errors import ArtifactError
from flagmega.evaluator import (
    DictWeightResolver,
    TorchEvaluator,
)
from flagmega.options import CompileOptions
from flagmega.runtime import load
from flagmega.targets.cpu.aarch64.target import CpuAarch64Target
from tests.codegen.cpp.test_cpu_artifact_runtime import torch as torch
from tests.codegen.cpp.test_cpu_artifact_runtime import pytestmark as pytestmark
from tests.codegen.cpp.test_cpu_artifact_runtime import TARGET as TARGET
from tests.codegen.cpp.test_cpu_artifact_runtime import _compile, _write, _add_module


from tests.codegen.cpp.test_cpu_grid_artifacts import _checkpoint, _rms_modules

def test_cpu_worker_elementwise_add_matches_one_worker_and_emulation(tmp_path):
    compiled = {
        policy: _compile(
            _add_module(),
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("elementwise", "add")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    artifacts = {
        policy: _write(module, tmp_path / f"add-{policy}")
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, -0.5, 2.0):
                lhs = torch.linspace(-2, 2, steps=51).reshape(3, 17).mul(scale).bfloat16()
                rhs = torch.linspace(1, -1, steps=51).reshape(3, 17).mul(scale).bfloat16()
                output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(lhs, rhs, output=output)
                runtime.run_into(output, lhs, rhs)
                expected = (lhs.float() + rhs.float()).bfloat16()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-4"], results["emulated"], strict=True):
        assert torch.equal(actual, expected)


def _slice_module():
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            kind = fm.tensor_type("bfloat16", (4, 8))
            value = self.input("value", kind, id="value")
            output = fm.F.tensors.slice(value, starts=(3, ), ends=(4, ), axes=(0, ), name="output")
            self.function("main", (value, ), (output, ))

    return Graph().build()


def test_cpu_worker_slice_matches_emulation(tmp_path):
    compiled = {
        policy: _compile(
            _slice_module(),
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("slice", "local")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    artifacts = {
        policy: _write(module, tmp_path / f"slice-{policy}")
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, -0.5, 2.0):
                value = torch.linspace(-2, 2, steps=32).reshape(4, 8).mul(scale).bfloat16()
                output = torch.full((1, 8), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = value[3:4].contiguous()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-4"], results["emulated"], strict=True):
        assert torch.equal(actual, expected)


def test_cpu_worker_runtime_count_is_bounded_and_preserves_results(tmp_path):
    worker = _write(
        _compile(_add_module(), execution_policy="cpu-worker/v1", worker_count=4),
        tmp_path / "add-runtime-workers",
    )
    emulated = _write(_compile(_add_module()), tmp_path / "add-runtime-emulated")
    for invalid in (0, 5, True, 2.0):
        with pytest.raises(ArtifactError, match="between 1 and the Artifact maximum 4"):
            load(worker, device="cpu", worker_count=invalid)
    with pytest.raises(ArtifactError, match="requires a loaded cpu-worker/v1 Artifact"):
        load(emulated, device="cpu", worker_count=1)

    results = {}
    for selected in (None, 2):
        runtime = load(worker, device="cpu", worker_count=selected)
        try:
            library = runtime._cpp_library()
            assert library.worker_count == 4
            assert library.selected_worker_count == (4 if selected is None else selected)
            lhs = torch.linspace(-2, 2, steps=51).reshape(3, 17).bfloat16()
            rhs = torch.linspace(1, -1, steps=51).reshape(3, 17).bfloat16()
            output = torch.full((3, 17), torch.nan, dtype=torch.bfloat16)
            runtime.prepare(lhs, rhs, output=output)
            runtime.run_into(output, lhs, rhs)
            torch.testing.assert_close(
                output, (lhs.float() + rhs.float()).bfloat16(), rtol=0, atol=0
            )
            results[selected] = output.clone()
        finally:
            runtime.close()
    assert torch.equal(results[None], results[2])


def test_cpu_worker_configuration_is_explicit_and_bounded():
    with pytest.raises(ValueError, match="positive integer"):
        CompileOptions(worker_count=0)
    with pytest.raises(ValueError, match="between 1 and 1024"):
        CpuAarch64Target(execution_policy="cpu-worker/v1", worker_count=1025)
    with pytest.raises(ValueError, match="requires execution_policy"):
        CpuAarch64Target(execution_policy="emulated-grid/v1", worker_count=4)
    default = CpuAarch64Target()
    assert default.execution_policy == "cpu-worker/v1"
    assert default.worker_count == default_cpu_worker_count()
    assert CpuAarch64Target(worker_count=4).worker_count == 4
    assert not default.machine.capability.supports_fp8
    assert CpuAarch64Target(
        execution_policy="emulated-grid/v1"
    ).machine.capability.supports_fp8


def test_cpu_worker_rms_norm_one_and_four_workers_match_and_reload(tmp_path):
    shape = (3, 17)
    original, explicit = _rms_modules(shape)
    compiled = {
        workers: _compile(
            explicit, execution_policy="cpu-worker/v1", worker_count=workers
        )
        for workers in (1, 4)
    }
    assert compiled[1].semantic_hash != compiled[4].semantic_hash
    descriptors = {
        workers: describe_cpp_package(module)
        for workers, module in compiled.items()
    }
    for descriptor in descriptors.values():
        assert descriptor["entry_template"] == "entrypoints/cpu_worker_call_graph.cpp.jinja"
        assert all(
            "/platforms/cpu_worker/" in template
            for template in descriptor["kernel_templates"]
        )
    weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    checkpoint = _checkpoint(weight)
    artifacts = {
        workers: _write(
            compiled[workers], tmp_path / f"rms-worker-{workers}",
            checkpoint=checkpoint,
        )
        for workers in (1, 4)
    }
    evaluator = TorchEvaluator(DictWeightResolver({"weight": weight}))
    base = torch.linspace(
        -2.0, 2.0, steps=shape[0] * shape[1], dtype=torch.float32
    ).reshape(shape).bfloat16()
    results = {}
    for workers, artifact in artifacts.items():
        manifest = json.loads((artifact / "artifact.json").read_text("utf-8"))
        codegen = manifest["codegen"]
        assert codegen["cpu_execution"]["execution_policy"] == "cpu-worker/v1"
        assert codegen["cpu_execution"]["worker_count"] == workers
        source = (artifact / codegen["source"]).read_text("utf-8")
        assert f"static int ftt_selected_workers = {workers};" in source
        assert "#pragma omp parallel num_threads(ftt_requested_workers)" in source
        assert source.count("#pragma omp parallel") == 1
        assert "set_cpu_thread(" not in source
        library = ctypes.CDLL(str(artifact / codegen["library"]))
        library.flagmega_execution_policy.restype = ctypes.c_char_p
        library.flagmega_worker_count.restype = ctypes.c_int
        assert library.flagmega_execution_policy() == b"cpu-worker/v1"
        assert library.flagmega_worker_count() == workers

        outputs = []
        statistics = []
        runtime = load(artifact, device="cpu")
        try:
            stats_pool = next(
                pool for pool in codegen["runtime_binding"]["pools"]
                if pool["name"] == "block_local_data"
            )
            for scale in (1.0, 2.0, 0.25):
                value = base.float().mul(scale).bfloat16()
                output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
                runtime._pool_values[stats_pool["name"]].fill_(0xA5)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = evaluator.run(original, {"value": value})[0]
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                stats = runtime.diagnostic_memory_pools()["block_local_data"][
                    "output.decomposed.stats"
                ].float().reshape(-1)[: shape[0]].clone()
                torch.testing.assert_close(
                    stats, value.float().square().sum(dim=-1),
                    atol=2e-4, rtol=2e-5,
                )
                outputs.append(output.clone())
                statistics.append(stats)
        finally:
            runtime.close()
        results[workers] = (outputs, statistics)

    for workers in (1, 4):
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(results[1][0], results[workers][0], strict=True)
        )
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(results[1][1], results[workers][1], strict=True)
        )

    from flagmega.runtime.backends.cpp.library import _CppPackageLibrary
    manifest = json.loads((artifacts[1] / "artifact.json").read_text("utf-8"))
    contract = dict(manifest["codegen"]["cpu_execution"], worker_count=4)
    with pytest.raises(ArtifactError, match="declares execution policy"):
        _CppPackageLibrary(
            artifacts[1] / manifest["codegen"]["library"],
            expected_arguments=len(manifest["codegen"]["runtime_binding"]["signature"]),
            execution_contract=contract,
        )

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-2.0, 2.0, steps=51, dtype=torch.float32).reshape(3, 17).bfloat16()
runtime.prepare(value)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run(value)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced worker team entered the kernel")
    else:
        assert torch.isfinite(runtime.run(value).float()).all()
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )

    manifest_path = artifacts[1] / "artifact.json"
    manifest["metadata"]["worker_count"] = 4
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ArtifactError, match="metadata worker_count"):
        load(artifacts[1], device="cpu")
