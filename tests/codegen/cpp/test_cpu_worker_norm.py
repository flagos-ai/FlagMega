# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
import os
import platform
import subprocess
import sys
import pytest
from flagmega import ir as fm
from flagmega.codegen.cpp import describe_cpp_package
from flagmega.evaluator import (
    DictWeightResolver,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.importer import MemoryCheckpoint, TensorInfo
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.rules.neutral import decompose_rms_norm_rule
from flagmega.runtime import load
from tests.codegen.cpp.test_cpu_artifact_runtime import torch as torch
from tests.codegen.cpp.test_cpu_artifact_runtime import pytestmark as pytestmark
from tests.codegen.cpp.test_cpu_artifact_runtime import TARGET as TARGET
from tests.codegen.cpp.test_cpu_artifact_runtime import _compile, _write

from tests.codegen.cpp.test_cpu_grid_artifacts import _checkpoint, _rms_modules


@pytest.mark.skipif(
    platform.system() != "Linux",
    reason="The exact reduction contract is specific to ARM Linux PyTorch",
)
@pytest.mark.parametrize(
    "execution_policy,worker_count", [(None, None), ("cpu-worker/v1", 1)]
)
def test_cpu_rms_norm_2048_matches_pytorch_reduction_exactly(
        tmp_path, execution_policy, worker_count):
    shape = (2, 2048)
    original, explicit = _rms_modules(shape)
    compiled = _compile(
        explicit, execution_policy=execution_policy, worker_count=worker_count
    )
    generator = torch.Generator().manual_seed(8)
    value = torch.randn(
        shape, generator=generator, dtype=torch.float32
    ).bfloat16()
    weight = torch.randn(
        shape[-1], generator=generator, dtype=torch.float32
    ).bfloat16()
    artifact = _write(
        compiled, tmp_path / f"rms-2048-{worker_count or 'emulated'}",
        checkpoint=_checkpoint(weight),
    )
    runtime = load(artifact, device="cpu")
    try:
        output = torch.full(shape, torch.nan, dtype=torch.bfloat16)
        runtime.prepare(value, output=output)
        runtime.run_into(output, value)
        stats = runtime.diagnostic_memory_pools()["block_local_data"][
            "output.decomposed.stats"
        ].float().reshape(-1)[: shape[0]]
    finally:
        runtime.close()
    expected_stats = value.float().square().sum(dim=-1)
    expected = TorchEvaluator(DictWeightResolver({"weight": weight})).run(
        original, {"value": value}
    )[0]
    assert torch.equal(stats, expected_stats)
    assert torch.equal(output, expected)


def _reusable_rms_modules(shape):
    class Graph(fm.Module):
        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            tensor = fm.tensor_type("bfloat16", shape)
            weight_type = fm.tensor_type("bfloat16", (shape[-1],))
            worker_value = self.input("worker_value", tensor, id="worker_value")
            worker_weight = self.input("worker_weight", weight_type, id="worker_weight")
            worker_output = fm.F.nn.rms_norm(
                worker_value, worker_weight, epsilon=1e-6,
                weight_bias=0.0, name="worker_output",
            )
            self.function(
                "worker", (worker_value, worker_weight), (worker_output,),
                attrs={"calling_convention": "device", "noinline": True, "reusable": True},
            )
            value = self.input("value", tensor, id="value")
            first_weight = self.weight(
                "first_weight", weight_type, source="memory", key="first_weight",
                id="first_weight",
            )
            second_weight = self.weight(
                "second_weight", weight_type, source="memory", key="second_weight",
                id="second_weight",
            )
            first = fm.F.builtin.call(
                value, first_weight, callee="worker", result_type=tensor, name="first",
            )
            output = fm.F.builtin.call(
                value, second_weight, callee="worker", result_type=tensor, name="output",
            )
            self.function("main", (value,), (first, output))

    original = Graph().build()
    decomposed = DataflowPass(
        "Decompose", (decompose_rms_norm_rule(),)
    ).run(original)
    explicit = replace(
        decomposed,
        nodes=tuple(
            replace(node, attrs={**node.attrs, "math_mode": "accurate"})
            if node.op == "nn.norm_apply" else node
            for node in decomposed.nodes
        ),
    )
    return original, explicit


def test_cpu_worker_reusable_function_binds_frames_and_joins_each_kernel(tmp_path):
    shape = (3, 17)
    original, explicit = _reusable_rms_modules(shape)
    compiled = {
        policy: _compile(
            explicit,
            execution_policy="cpu-worker/v1" if policy else None,
            worker_count=policy,
        )
        for policy in (None, 1, 4)
    }
    descriptors = {
        policy: describe_cpp_package(module) for policy, module in compiled.items()
    }
    worker = descriptors[4]
    definition, = worker["device_functions"]
    calls = [event for event in worker["entry_events"] if event["kind"] == "function_call"]
    assert [event["callee"] for event in calls] == ["worker", "worker"]
    assert calls[0]["arguments"] != calls[1]["arguments"]
    assert {"worker_value", "worker_weight"}.issubset(definition["signature_arguments"])
    assert [
        event["kind"] for event in worker["entry_events"] if event["kind"] != "barrier"
    ] == [
        "tir.kernel_call", "function_call", "function_call",
    ]
    assert [event["kind"] for event in definition["schedule"]["consumer_events"]] == [
        "tir.kernel_call",
    ]

    first_weight = torch.linspace(
        0.5, 1.5, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    second_weight = torch.linspace(
        1.25, 0.75, steps=shape[-1], dtype=torch.float32
    ).bfloat16()
    weights = {"first_weight": first_weight, "second_weight": second_weight}
    checkpoint = MemoryCheckpoint(
        {},
        {
            name: TensorInfo(name, fm.DType.BFLOAT16, tuple(value.shape), "memory")
            for name, value in weights.items()
        },
        weights,
    )
    artifacts = {
        policy: _write(
            module, tmp_path / f"reusable-rms-{policy or 'emulated'}",
            checkpoint=checkpoint,
        )
        for policy, module in compiled.items()
    }
    source = (artifacts[4] / "generated_kernels.cpp").read_text("utf-8")
    assert source.count("#pragma omp parallel") == 1
    assert "static int ftt_selected_workers = 4;" in source
    assert "_flagmega_function_worker(" in source
    assert "set_cpu_thread(" not in source

    evaluator = TorchEvaluator(DictWeightResolver(weights))
    base = torch.linspace(
        -2.0, 2.0, steps=shape[0] * shape[1], dtype=torch.float32
    ).reshape(shape).bfloat16()
    results = {}
    for policy, artifact in artifacts.items():
        runtime = load(artifact, device="cpu")
        try:
            round_outputs = []
            for scale in (1.0, 2.0, 0.25):
                value = base.float().mul(scale).bfloat16()
                outputs = tuple(torch.full(shape, torch.nan, dtype=torch.bfloat16) for _ in range(2))
                for name, pool in runtime._pool_values.items():
                    if name != "rdata":
                        pool.fill_(0xA5)
                runtime.prepare(value, *outputs)
                runtime.run_into(value, *outputs)
                expected = evaluator.run(original, {"value": value})
                for actual, reference in zip(outputs, expected, strict=True):
                    torch.testing.assert_close(actual, reference, atol=0.04, rtol=0.02)
                    assert torch.isfinite(actual.float()).all()
                round_outputs.append(tuple(item.clone() for item in outputs))
            results[policy] = round_outputs
        finally:
            runtime.close()
    for policy in (None, 4):
        for actual_round, expected_round in zip(results[1], results[policy], strict=True):
            assert all(
                torch.equal(actual, expected)
                for actual, expected in zip(actual_round, expected_round, strict=True)
            )

    program = r'''
import sys
import torch
from flagmega.errors import RuntimeContractError
from flagmega.runtime import load
runtime = load(sys.argv[1], device="cpu")
value = torch.linspace(-2.0, 2.0, steps=51, dtype=torch.float32).reshape(3, 17).bfloat16()
outputs = tuple(torch.full((3, 17), torch.nan, dtype=torch.bfloat16) for _ in range(2))
runtime.prepare(value, *outputs)
try:
    try:
        runtime.run_into(value, *outputs)
    except RuntimeContractError as error:
        assert "error -2" in str(error), str(error)
        assert all(torch.isnan(output.float()).all() for output in outputs)
    else:
        raise AssertionError("A reduced reusable worker team entered the kernel")
finally:
    runtime.close()
'''
    subprocess.run(
        [sys.executable, "-c", program, str(artifacts[4])],
        check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}, timeout=30,
    )
