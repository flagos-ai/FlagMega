# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The prefill GDN norm remains FP32 until the SiLU product is stored."""

import pytest

from flagmega.compiler.core.importer import apply_numerical_profile
from flagmega.compiler.models.qwen3_5 import Qwen35MoeImporter
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.compiler.core.importer.numerics import VLLM_AE10_INDUCTOR_LEVEL3
from flagmega import ir as fm
from flagmega.compiler.models.qwen3_5.tests.helpers import checkpoint, ragged_inputs


def test_prefill_normalization_has_no_intermediate_bf16_store():
    torch = pytest.importorskip("torch")
    from flagmega.compiler.core.evaluator import CheckpointWeightResolver, TorchEvaluator
    from flagmega.runtime.states import create_gdn_state
    from flagmega.runtime.states import create_paged_attention_state

    source = checkpoint(with_values=True)
    importer = Qwen35MoeImporter(source, batch=RaggedBatch(3, 1))
    module = apply_numerical_profile(importer.import_module(), VLLM_AE10_INDUCTOR_LEVEL3)
    _, trace = TorchEvaluator(CheckpointWeightResolver(source)).run_with_trace(
        module, ragged_inputs([7, 11, 5], create_gdn_state(importer.gdn_config),
                                  create_paged_attention_state(importer.paged_config)))
    node = module.node_map["decode_linear_recurrent"]
    _, qkv, z, _, beta, decay, rate, bias, weight = (trace[value] for value in node.inputs)
    attrs = node.attrs
    key_heads, value_heads = attrs["num_key_heads"], attrs["num_value_heads"]
    k, v = attrs["key_head_dim"], attrs["value_head_dim"]
    query, key, value = qkv.float().split((key_heads * k, key_heads * k, value_heads * v), dim=-1)
    query, key = (value.reshape(-1, key_heads, k).repeat_interleave(value_heads // key_heads, dim=1)
                  for value in (query, key))
    query, key = (value / (value.square().sum(-1, keepdim=True) + attrs["qk_norm_epsilon"]).sqrt()
                  for value in (query, key))
    if attrs["round_normalized_qk"]:
        query, key = query.to(qkv.dtype).float(), key.to(qkv.dtype).float()
    betas = beta.float().sigmoid()
    if attrs["round_beta"]:
        betas = betas.to(beta.dtype).float()
    decays = (-rate.float().exp() * torch.nn.functional.softplus(decay.float() + bias.float())).exp()
    state = torch.zeros(value_heads, k, v)
    wide_outputs, rounded_outputs = [], []
    for row in range(qkv.shape[0]):
        state = state * decays[row, :, None, None]
        delta = (value[row].reshape(value_heads, v) - (state * key[row, :, :, None]).sum(1))
        state = state + key[row, :, :, None] * (delta * betas[row, :, None])[:, None, :]
        core = (state * (query[row] * k ** -0.5)[:, :, None]).sum(1)
        if attrs["round_core"]:
            core = core.to(z.dtype).float()
        norm = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + attrs["epsilon"]) * weight.float()
        gate = torch.nn.functional.silu(z[row].float().reshape(value_heads, v))
        wide_outputs.append((norm * gate).flatten())
        rounded_outputs.append((norm.bfloat16().float() * gate).flatten())
    expected = torch.stack(wide_outputs).bfloat16()
    assert not torch.equal(expected, torch.stack(rounded_outputs).bfloat16())
    torch.testing.assert_close(trace[node.id][0], expected, rtol=0, atol=0)


@pytest.mark.parametrize("phase,tokens", [("decode", 1), ("prefill", 3)])
def test_native_projection_stores_survive_private_widening(phase, tokens):
    from flagmega.compiler.core.rewrite import DataflowRewriter
    from flagmega.compiler.core.rewrite.algebraic.fold_matmul_cast import fold_matmul_cast_rule

    importer = Qwen35MoeImporter(checkpoint(), batch=RaggedBatch(tokens, 1))
    module = apply_numerical_profile(importer.import_module(), VLLM_AE10_INDUCTOR_LEVEL3)
    projections = {
        node.id
        for node in module.nodes
        if node.op == "math.matmul" and node.type.dtype == fm.DType.BFLOAT16
    }
    result = DataflowRewriter((fold_matmul_cast_rule(), )).rewrite(module)
    assert projections <= result.node_map.keys()
    assert all(result.node_map[identity].type.dtype == fm.DType.BFLOAT16 for identity in projections)
