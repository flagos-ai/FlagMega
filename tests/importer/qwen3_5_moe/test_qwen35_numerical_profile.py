# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Pinned hybrid-decoder frontend numerical contracts."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import ImporterError, StageError
from flagmega.importer import apply_numerical_profile, import_model
from flagmega.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3
from flagmega.ir.ops.nn.recurrent.gated_delta_net import GatedDeltaNet
from tests.importer.qwen3_5_moe.helpers import checkpoint, ragged_inputs


@pytest.mark.parametrize('mode', ('decode', 'prefill'))
def test_native_expert_projections_keep_ordered_mma_contract(mode):
    options = {'max_batched_tokens': 32} if mode == 'prefill' else {}
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3, **options)
    experts = tuple(n for n in module.nodes if n.op == 'nn.sparse_experts')
    assert experts
    assert all(n.attrs['reduction_order'] == 'mma_k16' for n in experts)


@pytest.mark.parametrize("mode", ("decode", "prefill"))
def test_native_qkv_retains_full_k_mma_contract(mode):
    options = {"max_batched_tokens": 32} if mode == "prefill" else {}
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3, **options)
    projections = tuple(n for n in module.nodes if n.op == "nn.qkv_parallel_linear")
    assert projections
    assert all(n.attrs["reduction_order"] == "mma_k16" for n in projections)


@pytest.mark.parametrize("mode", ("decode", "prefill"))
def test_native_attention_keeps_fa3_probability_store_and_block_order(mode):
    options = {"max_batched_tokens": 32} if mode == "prefill" else {}
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3, **options)
    attention = tuple(n for n in module.nodes if n.op == "nn.paged_attention")
    assert attention
    assert all(n.attrs["probability_rounding"] == "online_bf16" for n in attention)
    assert all(n.attrs["softmax_block_size"] == 80 and n.attrs["softmax_traversal"] == "reverse" for n in attention)


@pytest.mark.parametrize("mode", ("decode", "prefill"))
def test_native_router_owns_scoring_and_ordered_normalization(mode):
    options = {"max_batched_tokens": 32} if mode == "prefill" else {}
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3, **options)
    for suffix in ("linear", "attention"):
        prefix = "decode_" + suffix
        routing = module.node_map[prefix + "_router_top_k"]
        assert routing.op == "nn.staged_routing"
        assert routing.attrs["arithmetic"] == "exp_grouped_reciprocal"
        assert routing.attrs["normalize"]
        assert module.node_map[routing.inputs[0]].id == prefix + "_router_logits"
        assert prefix + "_router_softmax" not in module.node_map
        weights = module.node_map[prefix + "_router_weights"]
        assert weights.op == "tensors.reshape"
        assert module.node_map[weights.inputs[0]].inputs == (routing.id, )


def test_profile_preserves_reuse_and_materializes_only_declared_rounding_boundaries():
    original = import_model(checkpoint())
    module = apply_numerical_profile(original, VLLM_AE10_INDUCTOR_LEVEL3)
    assert len(module.functions) == len(original.functions)
    assert [node.attrs["callee"] for node in module.nodes if node.op == "builtin.call"
            ] == [node.attrs["callee"] for node in original.nodes if node.op == "builtin.call"]
    for name in ("decode_linear", "decode_attention"):
        nodes = module.node_map
        assert nodes[name + "_hidden"].type.dtype == fm.DType.FLOAT32
        assert nodes[name + "_input_norm"].type.dtype == fm.DType.BFLOAT16
        assert nodes[name + "_post_norm"].type.dtype == fm.DType.BFLOAT16
        for suffix in ("_attention_residual", "_moe_output", "_output"):
            assert nodes[name + suffix].type.dtype == fm.DType.FLOAT32
        residual = nodes[name + "_attention_residual.residual_bf16"]
        assert residual.op == "tensors.cast" and residual.type.dtype == fm.DType.BFLOAT16
        experts = nodes[name + "_routed_experts"]
        assert experts.attrs["round_projections"] and experts.attrs["round_activation"]
        assert not experts.attrs["round_down_projection"] and experts.attrs["round_weighted_output"]
    conv = module.node_map["decode_linear_convolution"]
    assert conv.attrs["round_products"] and not conv.attrs["round_before_activation"]
    assert conv.attrs["accumulation_order"] == "chronological"
    recurrent = module.node_map["decode_linear_recurrent"]
    assert recurrent.attrs["qk_norm_mode"] == "add" and recurrent.attrs["qk_norm_epsilon"] == 1e-6
    # Native fused_recurrent_gated_delta_rule_packed_decode_kernel keeps
    # normalized Q/K in FP32 and explicitly rounds sigmoid beta to BF16.
    # The separate prefill preparation path has different store boundaries.
    assert not recurrent.attrs["round_normalized_qk"]
    assert recurrent.attrs["round_beta"] and recurrent.attrs["round_core"]
    weight = module.node_map[GatedDeltaNet.norm_weight.read(recurrent.inputs)]
    assert weight.op == "tensors.cast" and weight.type.dtype == fm.DType.BFLOAT16
    for node in module.nodes:
        if node.op == "nn.rope":
            assert all(module.node_map[value].type.dtype == fm.DType.BFLOAT16 for value in node.inputs)
            assert node.type.dtype == fm.DType.BFLOAT16
            assert all(module.node_map[value].op != "tensors.cast" for value in node.inputs)
    rotary, = (node for node in module.nodes if node.op == "nn.rotary_embedding")
    assert rotary.attrs["output_dtype"] == "bfloat16"
    assert rotary.attrs["math_mode"] == "accurate"
    assert len(rotary.attrs["inverse_frequencies"]) == rotary.attrs["head_dim"] // 2


def test_profile_is_idempotent_and_python_round_trip_keeps_contract(tmp_path):
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3)
    assert apply_numerical_profile(module, VLLM_AE10_INDUCTOR_LEVEL3).semantic_hash == module.semantic_hash
    path = tmp_path / "decode.py"
    fm.emit_module(module, path)
    loaded = fm.load_module(path)
    assert loaded.semantic_hash == module.semantic_hash
    assert loaded.metadata["numerical_profile_reference"]["phase"] == "decode"
    with pytest.raises(ImporterError, match="Cannot change"):
        apply_numerical_profile(module, "default")
    with pytest.raises(ImporterError, match="require imported"):
        apply_numerical_profile(replace(module, stage="target_independent"), VLLM_AE10_INDUCTOR_LEVEL3)


def test_shared_expert_gate_preserves_eager_sigmoid_store_inside_moe_custom_op():
    module = import_model(checkpoint(), numerical_profile=VLLM_AE10_INDUCTOR_LEVEL3)
    for name in ("decode_linear", "decode_attention"):
        gate = module.node_map[name + "_shared_gate"]
        assert gate.op == "math.sigmoid" and gate.type.dtype == fm.DType.BFLOAT16
        scaled = module.node_map[name + "_shared_experts"]
        assert scaled.op == "nn.sparse_experts" and scaled.type.dtype == fm.DType.BFLOAT16
        assert scaled.attrs["round_projections"] and scaled.attrs["round_down_projection"]
        assert not scaled.attrs["round_activation"]
    # This separate gate is in the surrounding compiled graph, where the
    # sigmoid and multiply are fused without a BF16 intermediate store.
    assert module.node_map["decode_attention_attention_gate"].type.dtype == fm.DType.FLOAT32


def test_profile_recognizes_gate_dependencies_in_older_anonymous_python_ir():
    module = import_model(checkpoint())
    renamed = {
        node.id: f"anonymous_sigmoid_{index}"
        for index, node in enumerate(module.nodes)
        if node.op == "math.sigmoid"
    }
    legacy = fm.verify_module(
        replace(
            module, nodes=tuple(
                replace(node, id=renamed.get(node.id, node.id), inputs=tuple(
                    renamed.get(value, value) for value in node.inputs)) for node in module.nodes)))
    namespace = {}
    exec(fm.module_source(legacy), namespace)
    result = apply_numerical_profile(namespace["MODULE"], VLLM_AE10_INDUCTOR_LEVEL3)
    for name in ("decode_linear", "decode_attention"):
        assert result.node_map[renamed[name + "_shared_gate"]].type.dtype == fm.DType.BFLOAT16
    assert result.node_map[renamed["decode_attention_attention_gate"]].type.dtype == fm.DType.FLOAT32


def test_wide_residual_and_moe_additions_follow_independent_arithmetic():
    torch = pytest.importorskip("torch")
    from flagmega.evaluator import CheckpointWeightResolver, TorchEvaluator
    from flagmega.importer import Qwen35MoeImporter
    from flagmega.runtime.states.gdn import create_gdn_state
    from flagmega.runtime.states.paged_attention import create_paged_attention_state
    source = checkpoint(with_values=True)
    importer = Qwen35MoeImporter(source)
    module = apply_numerical_profile(importer.import_module(), VLLM_AE10_INDUCTOR_LEVEL3)
    _, trace = TorchEvaluator(CheckpointWeightResolver(source)).run_with_trace(
        module, ragged_inputs([7], create_gdn_state(importer.gdn_config),
                                  create_paged_attention_state(importer.paged_config)))
    for name in ("decode_linear", "decode_attention"):
        residual = trace[name + "_hidden"].bfloat16().float() + trace[name + "_attention_output"].float()
        torch.testing.assert_close(trace[name + "_attention_residual"], residual, rtol=0, atol=0)
        # The pinned generated Inductor kernel removes intermediate BF16
        # casts across both additions; its shared/routed input loads are BF16.
        moe = module.node_map[name + "_moe_output"]
        expected_moe = trace[moe.inputs[0]].float() + trace[moe.inputs[1]].float()
        torch.testing.assert_close(trace[name + "_output"], residual + expected_moe, rtol=0, atol=0)


def test_numerical_profile_requires_open_constants():
    module = import_model(checkpoint())
    frozen = replace(module, metadata={**module.metadata, "constant_phase": "frozen"})
    with pytest.raises(StageError, match="requires constants_open IR"):
        apply_numerical_profile(frozen, VLLM_AE10_INDUCTOR_LEVEL3)
