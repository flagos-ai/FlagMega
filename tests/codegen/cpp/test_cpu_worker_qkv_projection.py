# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
import pytest
from flagmega import ir as fm
from flagmega.codegen.cpp import describe_cpp_package
from flagmega.compiler import Compiler
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.options import CompileOptions
from flagmega.runtime import load
from flagmega.selection import override_plan
from tests.codegen.cpp.test_cpu_artifact_runtime import torch as torch
from tests.codegen.cpp.test_cpu_artifact_runtime import pytestmark as pytestmark
from tests.codegen.cpp.test_cpu_artifact_runtime import TARGET as TARGET
from tests.codegen.cpp.test_cpu_artifact_runtime import _write


from tests.codegen.cpp.test_cpu_grid_artifacts import _checkpoint

def _packed_gemv(k, n, workers=None, implementation=None):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, k)), id="value"
            )
            weight = self.weight(
                "weight", fm.tensor_type("bfloat16", (n, k)),
                source="memory", key="weight", id="weight",
            )
            projection = fm.F.math.matmul(
                value, weight, transpose_b=True, name="projection"
            )
            self.function("main", (value,), (projection,))

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    proposed = compiler.compile(Graph().build(), stop_after="propose-tir").module
    point = next(
        point for point in proposed.selection_points
        if point.id == "tir.projection.vectorized.compute"
    )
    implementation = implementation or "tir.dense_matmul.packed_k_major_gemv"
    assert implementation in {candidate.id for candidate in point.candidates}
    selected = compiler.run_stage(
        proposed, "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation),)),
    ).module
    return compiler.compile(selected).module


@pytest.mark.parametrize("k,n,implementation", [
    (32, 16, "tir.dense_matmul.packed_k_major_gemv"),
    (528, 24, "tir.dense_matmul.packed_k_major_gemv_tn16_bk128"),
])
def test_cpu_worker_packed_gemv_uses_packed_weights_and_matches(
    tmp_path, k, n, implementation
):
    compiled = {
        policy: _packed_gemv(k, n, workers, implementation)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    descriptors = {
        policy: describe_cpp_package(module) for policy, module in compiled.items()
    }
    for policy, descriptor in descriptors.items():
        calls = [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ]
        assert calls == [("dense_matmul", "packed_k_major_gemv")]
        assert not descriptor["distributed_entry"]
        assert descriptor["entry_events"]
        assert all(
            event["kind"] == "tir.kernel_call"
            for event in descriptor["entry_events"]
        )
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    weight = torch.linspace(
        -1.0, 1.0, steps=n * k, dtype=torch.float32
    ).reshape(n, k).bfloat16()
    checkpoint = _checkpoint(weight)
    artifacts = {
        policy: _write(
            module, tmp_path / f"gemv-{k}-{n}-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        outputs = []
        runtime = load(artifact, device="cpu")
        try:
            for scale in (1.0, 0.25, -2.0):
                value = torch.linspace(
                    -1.5, 1.5, steps=k, dtype=torch.float32
                ).reshape(1, k).mul(scale).bfloat16()
                output = torch.full((1, n), torch.nan, dtype=torch.bfloat16)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                expected = (value.float() @ weight.float().T).bfloat16()
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs

    for actual, expected in zip(
        results["worker-1"], results["worker-4"], strict=True
    ):
        assert torch.equal(actual, expected)
    for actual, expected in zip(
        results["emulated"], results["worker-1"], strict=True
    ):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
k = int(sys.argv[2])
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-1.5, 1.5, steps=k, dtype=torch.float32).reshape(1, k).bfloat16()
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
    artifact = artifacts["worker-4"]
    subprocess.run(
        [sys.executable, "-c", program, str(artifact), str(k)],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact), str(k)],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )


def _packed_glu(workers=None):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, 32)), id="value"
            )
            gate = self.weight(
                "gate", fm.tensor_type("bfloat16", (64, 32)),
                source="memory", key="gate", id="gate",
            )
            up = self.weight(
                "up", fm.tensor_type("bfloat16", (64, 32)),
                source="memory", key="up", id="up",
            )
            output = fm.F.nn.dense_matmul_glu(
                value, gate, up, activation="silu", round_activation=True,
                name="glu",
            )
            self.function("main", (value,), (output,))

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    proposed = compiler.compile(Graph().build(), stop_after="propose-tir").module
    implementation = "tir.dense_matmul_glu.packed_k_major_gemv_tn16"
    point = next(
        point for point in proposed.selection_points
        if implementation in {candidate.id for candidate in point.candidates}
    )
    selected = compiler.run_stage(
        proposed, "lower-tir",
        plan=override_plan(proposed, ((point.id, implementation),)),
    ).module
    return compiler.compile(selected).module


def test_cpu_worker_packed_glu_preserves_rounding_and_matches(tmp_path):
    compiled = {
        policy: _packed_glu(workers)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [(call["family"], call["variant"]) for call in descriptor["render_calls"]] == [
            ("dense_matmul_glu", "packed_k_major_gemv")
        ]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )
    gate = torch.linspace(-1, 1, steps=2048).reshape(64, 32).bfloat16()
    up = torch.linspace(1, -1, steps=2048).reshape(64, 32).bfloat16()
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(name, fm.DType.BFLOAT16, (64, 32), "memory")
            for name in ("gate", "up")
        },
        {"gate": gate, "up": up},
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"glu-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        outputs = []
        try:
            for scale in (1.0, 0.25, -2.0):
                value = torch.linspace(-1.5, 1.5, steps=32).reshape(1, 32).mul(scale).bfloat16()
                output = torch.full((1, 64), torch.nan, dtype=torch.bfloat16)
                for name, pool in runtime._pool_values.items():
                    if name != "rdata":
                        pool.fill_(0xA5)
                runtime.prepare(value, output=output)
                runtime.run_into(output, value)
                gate_value = (value.float() @ gate.float().T).bfloat16().float()
                up_value = (value.float() @ up.float().T).bfloat16().float()
                activated = (gate_value * torch.sigmoid(gate_value)).bfloat16().float()
                expected = (activated * up_value).bfloat16()
                torch.testing.assert_close(output, expected, atol=0.02, rtol=0.02)
                outputs.append(output.clone())
        finally:
            runtime.close()
        results[policy] = outputs
    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["emulated"], results["worker-1"], strict=True):
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)


def _qkv(workers=None):
    class Graph(fm.Module):
        def forward(self):
            value = self.input(
                "value", fm.tensor_type("bfloat16", (1, 64)), id="value"
            )
            weights = [
                self.weight(
                    name, fm.tensor_type("bfloat16", (64, size)),
                    source="memory", key=name, id=name,
                )
                for name, size in (("q", 64), ("k", 32), ("v", 32))
            ]
            none = fm.F.builtin.none()
            qkv = fm.F.nn.qkv_parallel_linear(
                value, *weights, *(none,) * 9,
                num_heads=2, num_kv_heads=1,
                output_data_type="bfloat16", name="qkv",
            )
            self.function(
                "main", (value,), tuple(fm.F.tensors.get_items(qkv, 0, 1, 2))
            )

    from flagmega.passes.distributed import AutoDistributedPass, solve_search_graph
    from flagmega.passes.distributed.materialize.materializer import (
        distribution_selection_state,
    )

    compiler = Compiler(CompileOptions(
        target=TARGET,
        codegen_backend="cpp",
        execution_policy="cpu-worker/v1" if workers is not None else None,
        worker_count=workers,
    ))
    distribution = compiler.compile(
        Graph(dialect="nn", stage="decomposed", entry="main").build(),
        stop_after="propose-distribution",
    ).module
    point = next(
        (point for point in distribution.selection_points
         if point.id == "distribution.qkv.packed_projection"),
        None,
    )
    if point is None:
        return compiler.compile(distribution).module
    candidate = next(
        candidate for candidate in point.candidates
        if candidate.parameters["reason"] == "broadcast-replicated"
    )
    graph = AutoDistributedPass._build_graph(distribution, compiler.target)
    result = solve_search_graph(
        graph, fixed_selections={"qkv.packed_projection": candidate.id}
    )
    _, records = distribution_selection_state(
        result, policy=compiler.target.distribution_policy.identity
    )
    distributed = compiler.run_stage(
        distribution, "auto-distributed",
        plan=override_plan(
            distribution,
            tuple((record.point_id, record.candidate_id) for record in records),
        ),
    ).module
    return compiler.compile(distributed).module


def test_cpu_worker_packed_qkv_matches_and_reloads(tmp_path):
    compiled = {
        policy: _qkv(workers)
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, module in compiled.items():
        descriptor = describe_cpp_package(module)
        assert [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ] == [("qkv_parallel_linear", "packed_fused_gemv")]
        assert not descriptor["distributed_entry"]
        assert all(
            event["kind"] == "tir.kernel_call"
            for event in descriptor["entry_events"]
        )
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(917)
    weights = {
        name: (torch.randint(-3, 4, (64, size), generator=generator).float() / 8).bfloat16()
        for name, size in (("q", 64), ("k", 32), ("v", 32))
    }
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(
                name, fm.DType.BFLOAT16, tuple(value.shape), "memory"
            )
            for name, value in weights.items()
        },
        weights,
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"qkv-{policy}", checkpoint=checkpoint
        )
        for policy, module in compiled.items()
    }
    results = {}
    values = [
        torch.randint(-3, 4, (1, 64), generator=generator).float()
        .mul(scale / 8).bfloat16()
        for scale in (1.0, 0.25, -2.0)
    ]
    for policy, artifact in artifacts.items():
        policy_outputs = []
        runtime = load(artifact, device="cpu")
        try:
            for value in values:
                outputs = tuple(
                    torch.full((1, size), torch.nan, dtype=torch.bfloat16)
                    for size in (64, 32, 32)
                )
                runtime.prepare(value, *outputs)
                runtime.run_into(value, *outputs)
                for output, weight in zip(outputs, weights.values(), strict=True):
                    expected = (value.float() @ weight.float()).bfloat16()
                    torch.testing.assert_close(output, expected, rtol=0, atol=0)
                policy_outputs.append(tuple(output.clone() for output in outputs))
        finally:
            runtime.close()
        results[policy] = policy_outputs

    for step, (one, four) in enumerate(zip(
        results["worker-1"], results["worker-4"], strict=True
    )):
        for actual, expected in zip(one, four, strict=True):
            assert torch.equal(actual, expected), (step, actual, expected)
    for one, emulated in zip(results["worker-1"], results["emulated"], strict=True):
        for actual, expected in zip(one, emulated, strict=True):
            assert torch.equal(actual, expected)

    program = r'''
import os
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.full((1, 64), 0.125, dtype=torch.bfloat16)
outputs = tuple(torch.empty((1, size), dtype=torch.bfloat16) for size in (64, 32, 32))
runtime.prepare(value, *outputs)
try:
    if os.environ.get("OMP_THREAD_LIMIT") == "1":
        try:
            runtime.run_into(value, *outputs)
        except RuntimeContractError as error:
            assert "error -2" in str(error), str(error)
        else:
            raise AssertionError("A reduced worker team entered the kernel")
    else:
        runtime.run_into(value, *outputs)
        assert all(torch.isfinite(output.float()).all() for output in outputs)
finally:
    runtime.close()
'''
    artifact = artifacts["worker-4"]
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True, env=os.environ.copy(), timeout=30,
    )
    subprocess.run(
        [sys.executable, "-c", program, str(artifact)],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )
