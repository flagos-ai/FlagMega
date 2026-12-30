# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
from flagmega import ir as fm
from flagmega.abi.native.config import CppCodegenConfig
from flagmega.compiler.core.codegen.cpp import describe_cpp_package
from flagmega.compiler.core.codegen.cpp.renderer import _describe_cpp_entry
from flagmega.errors import CodegenError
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


def _paged_attention(*, probability_rounding="normalized", num_blocks=3, softmax_block_size=64):
    config = PagedAttentionStateConfig(
        1, 1, 16, block_size=2, num_blocks=num_blocks, lanes=8,
    )

    class Graph(fm.Module):
        def __init__(self):
            super().__init__(
                dialect="high_level", stage="imported", entry="main",
                metadata={"auto_distribution": {"placement": fm.Placement((1, 1), "yx", "bb").to_data()}},
            )

        def forward(self):
            query = self.input("query", fm.tensor_type("bfloat16", (1, 2, 16)))
            state = self.input("state", config.ref_type)
            result = fm.F.nn.paged_attention(
                query, state, fm.F.builtin.scalar_const(fm.tensor_type("int32", ()), 0),
                scale=0.25, layout=("seq", "head", "dim"), hidden_size=32,
                probability_rounding=probability_rounding,
                softmax_block_size=softmax_block_size, name="attention",
            )
            self.function("main", (query, state), (result,))

    return Graph().build(), config


@pytest.mark.parametrize("probability_rounding", ("normalized", "online_bf16"))
def test_cpu_worker_paged_attention_partial_and_combine_match(
    tmp_path, probability_rounding,
):
    module, config = _paged_attention(
        probability_rounding=probability_rounding, softmax_block_size=16,
    )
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
        families = {(call["family"], call["variant"]) for call in descriptor["render_calls"]}
        assert ("paged_attention_partial", "decode_t16") in families
        assert ("paged_attention_combine", "decode") in families
        if policy.startswith("worker"):
            assert tuple(descriptor["grid"]) == (1, 1, 1)
            assert descriptor["distributed_entry"]
            assert [event["kind"] for event in descriptor["entry_events"]] == [
                "tir.kernel_call", "barrier", "tir.kernel_call",
            ]
            assert all(
                "/platforms/cpu_worker/" in template
                for template in descriptor["kernel_templates"]
            )

    generator = torch.Generator().manual_seed(319)
    query = (torch.randint(-3, 4, (1, 2, 16), generator=generator).float() / 8).bfloat16()
    cache = (torch.randint(-3, 4, (3, 1, 2, 2, 1, 2, 8), generator=generator).float() / 8).bfloat16()
    results = {}
    for policy, artifact_module in compiled.items():
        artifact = _write(artifact_module, tmp_path / f"attention-{policy}")
        runtime = load(artifact, device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            reference_state = create_paged_attention_state(config, device="cpu")
            page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(cache)
            reference_state.kv_caches.copy_(cache)
            policy_results = []
            for context in (1, 2, 3, 5):
                state.seq_lens.fill_(context)
                reference_state.seq_lens.fill_(context)
                state.slot_mapping.fill_(context - 1)
                reference_state.slot_mapping.fill_(context - 1)
                output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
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
                        buffers[names[0]] = query
                for _, names in binding.outputs:
                    assert len(names) == 1
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output,
                    expected.reshape_as(output),
                    rtol=1 / 128,
                    atol=1 / 256,
                    msg=f"{policy} attention mismatch at context {context}",
                )
                assert state.sequence_length == context
                assert state.slot_mapping.item() == context - 1
                assert torch.equal(state.kv_caches, cache)
                policy_results.append(output.clone())
            results[policy] = policy_results
        finally:
            runtime.close()

    for actual, expected in zip(results["worker-1"], results["worker-4"], strict=True):
        assert torch.equal(actual, expected)
    for actual, expected in zip(results["worker-1"], results["emulated"], strict=True):
        if probability_rounding == "normalized":
            assert torch.equal(actual, expected)
        else:
            torch.testing.assert_close(actual, expected, rtol=1 / 128, atol=1 / 256)


def test_cpu_emulated_paged_attention_normalized_probability_rounding(tmp_path):
    module, config = _paged_attention()
    artifact_module = _compile(module)
    runtime = load(_write(artifact_module, tmp_path / "attention-normalized-emulated"), device="cpu")
    evaluator = TorchEvaluator(DictWeightResolver({}))
    query = torch.zeros((1, 2, 16), dtype=torch.bfloat16)
    cache = torch.zeros((3, 1, 2, 2, 1, 2, 8), dtype=torch.bfloat16)
    page_table = torch.tensor([[2, 0, 1]], dtype=torch.int32)
    values = torch.tensor([-2.5, 2.25, -6.0], dtype=torch.bfloat16)
    for token, value in enumerate(values):
        physical_block = int(page_table[0, token // 2])
        cache[physical_block, 0, 1, token % 2, 0, 0, 0] = value
    state = create_paged_attention_state(config, device="cpu")
    reference_state = create_paged_attention_state(config, device="cpu")
    for value in (state, reference_state):
        value.block_table.copy_(page_table)
        value.kv_caches.copy_(cache)
        value.seq_lens.fill_(3)
        value.slot_mapping.fill_(2)
    try:
        output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
        expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
        buffers = {}
        binding = runtime.buffer_plan.function_map[artifact_module.entry]
        for value, names in binding.parameters:
            node = artifact_module.node_map[value]
            if isinstance(node.type, fm.RefType):
                buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                    names, node.type.fields, strict=True,
                ))
            else:
                buffers[names[0]] = query
        for _, names in binding.outputs:
            buffers[names[0]] = output
        arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
        runtime.prepare(*arguments)
        runtime.run_into(*arguments)
        assert expected[0, 0, 0].item() == -2.09375
        assert torch.equal(output, expected.reshape_as(output))
    finally:
        runtime.close()


@pytest.mark.parametrize("probability_rounding", ("normalized", "online_bf16"))
def test_cpu_paged_attention_rounding_crosses_token_tiles(
    tmp_path, probability_rounding,
):
    module, config = _paged_attention(
        probability_rounding=probability_rounding, num_blocks=12,
    )
    compiled = {
        workers: _compile(
            module,
            execution_policy="cpu-worker/v1" if workers is not None else None,
            worker_count=workers,
        )
        for workers in ((None, 1, 4) if probability_rounding == "normalized" else (1, 4))
    }
    generator = torch.Generator().manual_seed(719)
    query = (torch.randn((1, 2, 16), generator=generator) / 4).bfloat16()
    cache = torch.randn(
        (12, 1, 2, 2, 1, 2, 8), generator=generator,
    ).bfloat16()
    page_table = torch.randperm(12, generator=generator).to(torch.int32).reshape(1, -1)
    results = {}
    for workers, artifact_module in compiled.items():
        runtime = load(_write(artifact_module, tmp_path / f"attention-long-{workers}"), device="cpu")
        evaluator = TorchEvaluator(DictWeightResolver({}))
        try:
            state = create_paged_attention_state(config, device="cpu")
            reference_state = create_paged_attention_state(config, device="cpu")
            state.block_table.copy_(page_table)
            reference_state.block_table.copy_(page_table)
            state.kv_caches.copy_(cache)
            reference_state.kv_caches.copy_(cache)
            worker_results = []
            for context in (15, 16, 17, 24):
                state.seq_lens.fill_(context)
                reference_state.seq_lens.fill_(context)
                state.slot_mapping.fill_(context - 1)
                reference_state.slot_mapping.fill_(context - 1)
                output = torch.full((1, 2, 16), torch.nan, dtype=torch.bfloat16)
                expected = evaluator.run(module, {"query": query, "state": reference_state})[0]
                buffers = {}
                binding = runtime.buffer_plan.function_map[artifact_module.entry]
                for value, names in binding.parameters:
                    node = artifact_module.node_map[value]
                    if isinstance(node.type, fm.RefType):
                        buffers.update((buffer, getattr(state, field)) for buffer, (field, _) in zip(
                            names, node.type.fields, strict=True,
                        ))
                    else:
                        buffers[names[0]] = query
                for _, names in binding.outputs:
                    buffers[names[0]] = output
                arguments = [buffers[str(arg["buffer"])] for arg in runtime.external_arguments]
                runtime.prepare(*arguments)
                runtime.run_into(*arguments)
                torch.testing.assert_close(
                    output, expected.reshape_as(output), rtol=1 / 128, atol=1 / 256,
                    msg=f"{probability_rounding} worker={workers} context={context}",
                )
                worker_results.append(output.clone())
            results[workers] = worker_results
        finally:
            runtime.close()
    for actual, expected in zip(results[1], results[4], strict=True):
        assert torch.equal(actual, expected)


def test_cpu_worker_rejects_sharded_normalized_paged_attention():
    module, _ = _paged_attention()
    compiled = _compile(module, execution_policy="cpu-worker/v1", worker_count=1)
    descriptor = describe_cpp_package(compiled)
    for call in descriptor["render_calls"]:
        if call["family"] == "paged_attention_partial":
            call["context_shards"] = 2
    with pytest.raises(
        CodegenError, match="normalized paged attention requires one context shard",
    ):
        _describe_cpp_entry(compiled, descriptor, config=CppCodegenConfig.from_env_or_defaults())
