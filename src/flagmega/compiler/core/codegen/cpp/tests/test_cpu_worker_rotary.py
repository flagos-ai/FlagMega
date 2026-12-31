# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
from flagmega import ir as fm
from flagmega.compiler.core.codegen.cpp import describe_cpp_package
from flagmega.compiler.core.evaluator import (
    DictWeightResolver,
    PagedAttentionStateConfig,
    TorchEvaluator,
    create_paged_attention_state,
)
from flagmega.runtime import load
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import torch as torch
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import pytestmark as pytestmark
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import TARGET as TARGET
from flagmega.compiler.core.codegen.cpp.tests.test_cpu_artifact_runtime import _compile, _write


def _rotary(tokens, head_dim=32, theta=10000.0, attention_scaling=1.2):
    config = PagedAttentionStateConfig(1, 2, 32)

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="distributed", stage="frozen_constants", entry="main",
                metadata={"auto_distribution": {"placement": fm.Placement((1, 1), "yx", "bb").to_data()}},
            )

        def forward(self):
            reference = self.input(
                "reference", fm.tensor_type("bfloat16", (tokens, 17)), id="reference"
            )
            state = self.input("state", config.ref_type, id="state")
            pair = fm.F.nn.rotary_embedding(
                reference, state, head_dim=head_dim, theta=theta,
                attention_scaling=attention_scaling, name="rotary",
            )
            self.function("main", (reference, state), (pair,))

    return config, Graph().build()


@pytest.mark.parametrize(
    "tokens,past,head_dim,theta,attention_scaling",
    [(1, 3, 32, 10000.0, 1.2), (3, 13, 32, 10000.0, 1.2), (1, 1, 128, 1000000.0, 1.0)],
)
def test_cpu_worker_rotary_decode_matches_reference_and_emulation(
    tmp_path, tokens, past, head_dim, theta, attention_scaling,
):
    config, module = _rotary(tokens, head_dim, theta, attention_scaling)
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        assert [
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        ] == [("rotary_embedding", "decode")]
        assert not descriptor["distributed_entry"]
        if policy.startswith("worker"):
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"rotary-{tokens}-{policy}")
        runtime = load(artifact, device="cpu")
        try:
            state = create_paged_attention_state(config, device="cpu")
            state.seq_lens.fill_(past)
            reference = torch.zeros((tokens, 17), dtype=torch.bfloat16)
            outputs = tuple(
                torch.full((tokens, 1, head_dim), torch.nan, dtype=torch.float32)
                for _ in range(2)
            )
            buffers = {}
            binding = runtime.buffer_plan.function_map[artifact_module.entry]
            for value, names in binding.parameters:
                if isinstance(artifact_module.node_map[value].type, fm.RefType):
                    buffers.update(zip(names, (
                        state.kv_caches, state.query_start_loc, state.seq_lens,
                        state.slot_mapping, state.block_table,
                    ), strict=True))
                else:
                    for name in names:
                        buffers[name] = reference
            for _, names in binding.outputs:
                buffers.update(zip(names, outputs, strict=True))
            arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
            runtime.prepare(*arguments)
            runtime.run_into(*arguments)
            angles = torch.outer(
                torch.arange(past, past + tokens).float(),
                theta ** (-torch.arange(0, head_dim, 2).float() / head_dim),
            )
            angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
            expected_pair = (
                angles.cos() * attention_scaling,
                angles.sin() * attention_scaling,
            )
            for actual, expected in zip(outputs, expected_pair, strict=True):
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
            if head_dim == 128:
                assert outputs[1][0, 0, 36] == expected_pair[1][0, 0, 36]
            assert state.sequence_length == past
            results[policy] = tuple(output.clone() for output in outputs)
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for actual, expected in zip(results["worker-1"], results[policy], strict=True):
            assert torch.equal(actual, expected)


def _two_layer_qkv_rope():
    config = PagedAttentionStateConfig(
        2, 1, 32, block_size=2, num_blocks=3, lanes=8,
    )

    mesh = fm.Placement((1, 1), "yx", "bb")
    broad = fm.SBP.broadcast()

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="high_level", stage="distributed", entry="main",
                metadata={"auto_distribution": {"placement": mesh.to_data()}},
            )

        def forward(self):
            q = self.input("q", fm.tensor_type("bfloat16", (1, 2, 32)))
            k = self.input("k", fm.tensor_type("bfloat16", (1, 1, 32)))
            v = self.input("v", k.type)
            scale = self.input("scale", fm.tensor_type("bfloat16", (32,)))
            bias = self.input("bias", scale.type)
            cos = self.input("cos", fm.tensor_type("float32", (1, 1, 16)))
            sin = self.input("sin", cos.type)
            state = self.input("state", config.ref_type)
            inputs = (q, k, v, scale, bias, cos, sin, state)

            def broadcast(value):
                return fm.F.distributed.boxing(value, fm.DistributedType(
                    value.type, (broad,) * value.type.rank, mesh,
                ))

            q, k, v, scale, bias, cos, sin = tuple(
                broadcast(value) for value in (q, k, v, scale, bias, cos, sin)
            )
            outputs = []
            for layer in range(2):
                result = fm.F.nn.qkv_rope_with_cache(
                    fm.F.builtin.tuple(q, k, v), scale, scale, bias, bias,
                    cos, sin, state,
                    fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), layer),
                    fm.F.builtin.scalar_const(fm.tensor_type("bool", ()), layer == 1),
                    fm.F.nn.norm_stats(q, axis=-1, use_mean=False),
                    fm.F.nn.norm_stats(k, axis=-1, use_mean=False),
                    q_axis=-1, q_epsilon=1e-6, q_use_mean=False,
                    q_round_before_scale=True,
                    k_axis=-1, k_epsilon=1e-6, k_use_mean=False,
                    k_round_before_scale=True, rotary_dim=16,
                    qkv_layout=("seq", "head", "dim"),
                    attention_layout=("seq", "head", "dim"),
                    name=f"qkv_{layer}",
                )
                query = fm.F.tensors.get_item(result, 0)
                outputs.append(fm.F.distributed.boxing(
                    query, query.type.tensor, name=f"query_{layer}",
                ))
            self.function("main", inputs, tuple(outputs))

    return Graph().build(), config


def test_cpu_worker_fused_qkv_rope_cache_two_calls_publish_once(tmp_path):
    module, config = _two_layer_qkv_rope()
    compiled = {
        policy: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers else None,
            worker_count=workers,
        )
        for policy, workers in (("emulated", None), ("worker-1", 1), ("worker-4", 4))
    }
    for policy, artifact_module in compiled.items():
        descriptor = describe_cpp_package(artifact_module)
        assert {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        } <= {
            ("norm_stats", "local"), ("qkv_rope_with_cache", "decode"),
            ("distributed_boxing", "tensor_load"), ("distributed_boxing", "tensor_store"),
        }
        assert ("qkv_rope_with_cache", "decode") in {
            (call["family"], call["variant"])
            for call in descriptor["render_calls"]
        }
        assert sum(
            event["kind"] == "tir.kernel_call"
            and event["family"] == "qkv_rope_with_cache"
            for event in descriptor["entry_events"]
        ) == 2
        if policy.startswith("worker"):
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(177)
    values = {
        name: (torch.randint(-3, 4, shape, generator=generator).float() / 8).bfloat16()
        for name, shape in (("q", (1, 2, 32)), ("k", (1, 1, 32)), ("v", (1, 1, 32)))
    }
    values["scale"] = (torch.randint(1, 5, (32,), generator=generator).float() / 8).bfloat16()
    values["bias"] = (torch.randint(-2, 3, (32,), generator=generator).float() / 16).bfloat16()
    values["cos"] = torch.full((1, 1, 16), 0.75)
    values["sin"] = torch.full((1, 1, 16), 0.625)
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"qkv-rope-{policy}")
        runtime = load(artifact, device="cpu")
        reference_state = create_paged_attention_state(config, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(torch.linspace(-1, 1, state.kv_caches.numel()).reshape_as(state.kv_caches).bfloat16())
            reference_state.kv_caches.copy_(state.kv_caches)
            policy_results = []
            for _ in range(4):
                outputs = tuple(
                    torch.full((1, 2, 32), torch.nan, dtype=torch.bfloat16)
                    for _ in range(2)
                )
                expected_outputs = evaluator.run(
                    module, {**values, "state": reference_state},
                )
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
                for (_, names), output in zip(binding.outputs, outputs, strict=True):
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                for actual, expected in zip(outputs, expected_outputs, strict=True):
                    torch.testing.assert_close(actual, expected.reshape_as(actual), rtol=0, atol=0)
                torch.testing.assert_close(state.kv_caches, reference_state.kv_caches, rtol=0, atol=0)
                assert state.sequence_length == reference_state.sequence_length
                assert torch.equal(state.slot_mapping, reference_state.slot_mapping)
                policy_results.append(tuple(output.clone() for output in outputs))
            assert state.sequence_length == 4
            results[policy] = policy_results
        finally:
            runtime.close()

    for policy in ("worker-4", "emulated"):
        for one_step, other_step in zip(results["worker-1"], results[policy], strict=True):
            for actual, expected in zip(one_step, other_step, strict=True):
                assert torch.equal(actual, expected)
