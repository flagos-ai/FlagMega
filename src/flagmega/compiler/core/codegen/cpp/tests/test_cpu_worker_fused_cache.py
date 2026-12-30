# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.compiler.core.codegen.cpp import describe_cpp_package
from flagmega.compiler.core.evaluator import (
    DictWeightResolver,
    PagedAttentionStateConfig,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.compiler.core.importer import MemoryCheckpoint, TensorInfo
from flagmega.runtime import load
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import torch as torch
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import pytestmark as pytestmark
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import TARGET as TARGET
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import _compile, _write


def _projected_qkv_rope():
    config = PagedAttentionStateConfig(
        1, 1, 32, block_size=2, num_blocks=3, lanes=8,
    )

    class Graph(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, 64)))
            weights = [
                self.weight(
                    name, fm.tensor_type("bfloat16", (64, size)),
                    source="memory", key=name, id=name,
                )
                for name, size in (
                    ("q_weight", 64), ("k_weight", 32), ("v_weight", 32),
                )
            ]
            scale = self.input("scale", fm.tensor_type("bfloat16", (32,)))
            bias = self.input("bias", scale.type)
            cos = self.input("cos", fm.tensor_type("float32", (1, 1, 16)))
            sin = self.input("sin", cos.type)
            state = self.input("state", config.ref_type)
            none = fm.F.builtin.none()
            projected = fm.F.nn.qkv_parallel_linear(
                value, *weights, *(none,) * 9,
                num_heads=2, num_kv_heads=1,
                output_data_type="bfloat16", name="qkv",
            )
            q, k, v = (
                fm.F.tensors.reshape(
                    fm.F.tensors.get_item(projected, index), shape,
                    name=f"{role}_view",
                )
                for index, (role, shape) in enumerate((
                    ("q", (1, 2, 32)), ("k", (1, 1, 32)), ("v", (1, 1, 32)),
                ))
            )
            result = fm.F.nn.qkv_rope_with_cache(
                fm.F.builtin.tuple(q, k, v), scale, scale, bias, bias,
                cos, sin, state,
                fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0),
                fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), True),
                fm.F.nn.norm_stats(q, axis=-1, use_mean=False),
                fm.F.nn.norm_stats(k, axis=-1, use_mean=False),
                q_axis=-1, q_epsilon=1e-6, q_use_mean=False,
                q_round_before_scale=True,
                k_axis=-1, k_epsilon=1e-6, k_use_mean=False,
                k_round_before_scale=True, rotary_dim=16,
                qkv_layout=("seq", "head", "dim"),
                attention_layout=("seq", "head", "dim"),
                name="apply",
            )
            self.function(
                "main", (value, scale, bias, cos, sin, state),
                (fm.F.tensors.get_item(result, 0, name="query"),),
            )

    return Graph(dialect="high_level", stage="imported", entry="main").build(), config


def test_cpu_worker_projected_qkv_inline_stats_and_cache_match(tmp_path):
    module, config = _projected_qkv_rope()
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("worker-1", 1), ("worker-4", 4), ("emulated", None))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        families = {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        }
        assert ("qkv_parallel_linear", "packed_fused_gemv") in families
        if policy.startswith("worker"):
            assert ("gather_reduce_qkv_rope_with_cache", "decode") in families
            assert ("qkv_rope_with_cache", "decode") not in families
            assert ("norm_stats", "local") not in families
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(613)
    weights = {
        name: (torch.randint(-3, 4, (64, size), generator=generator).float() / 8).bfloat16()
        for name, size in (
            ("q_weight", 64), ("k_weight", 32), ("v_weight", 32),
        )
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
    values = {
        "value": (torch.randint(-3, 4, (1, 64), generator=generator).float() / 8).bfloat16(),
        "scale": (torch.randint(1, 5, (32,), generator=generator).float() / 8).bfloat16(),
        "bias": (torch.randint(-2, 3, (32,), generator=generator).float() / 16).bfloat16(),
        "cos": torch.full((1, 1, 16), 0.75),
        "sin": torch.full((1, 1, 16), 0.625),
    }
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(
            artifact_module, tmp_path / f"projected-qkv-rope-{policy}",
            checkpoint=checkpoint,
        )
        runtime = load(artifact, device="cpu")
        reference_state = create_paged_attention_state(config, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver(weights))
        try:
            state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            initial_cache = torch.linspace(
                -1, 1, state.kv_caches.numel()
            ).reshape_as(state.kv_caches).bfloat16()
            state.kv_caches.copy_(initial_cache)
            reference_state.kv_caches.copy_(initial_cache)
            policy_results = []
            for _ in range(4):
                output = torch.full((1, 2, 32), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(
                    module,
                    {**values, **weights, "state": reference_state},
                )[0]
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        assert len(names) == 1
                        buffers[names[0]] = values[node.attrs["name"]]
                for _, names in binding.outputs:
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output, expected.reshape_as(output), rtol=0, atol=0,
                    msg=f"{policy} inline QKV mismatch",
                )
                torch.testing.assert_close(
                    state.kv_caches, reference_state.kv_caches, rtol=0, atol=0
                )
                assert state.sequence_length == reference_state.sequence_length
                assert torch.equal(state.slot_mapping, reference_state.slot_mapping)
                policy_results.append(output.clone())
            assert state.sequence_length == 4
            results[policy] = policy_results
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for actual, expected in zip(results["worker-1"], results[policy], strict=True):
            assert torch.equal(actual, expected)
