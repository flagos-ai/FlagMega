# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.evaluator import DictWeightResolver, PagedAttentionStateConfig, TorchEvaluator, create_paged_attention_state
from flagmega.ir import F
from flagmega.ir.functional import construction_scope

torch = pytest.importorskip("torch")


def _decode_step(config):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    layout = ("seq", "head", "dim")
    with construction_scope(builder):
        query = builder.var("q", ir.tensor_type("bfloat16", (1, 2, 8)))
        key = builder.var("k", ir.tensor_type("bfloat16", (1, 1, 8)))
        value = builder.var("v", key.type)
        cache = builder.var("state", config.ref_type)
        layer = F.builtin.splat_const(ir.tensor_type("int32", ()), 0)
        advance = F.builtin.splat_const(ir.tensor_type("bool", ()), True)
        stay = F.builtin.splat_const(ir.tensor_type("bool", ()), False)
        state = F.nn.update_paged_attention_kv_cache(key, cache, layer, stay, cache_kind="key", layout=layout)
        state = F.nn.update_paged_attention_kv_cache(value, state, layer, advance, cache_kind="value", layout=layout)
        result = F.nn.paged_attention(query, state, layer, scale=8 ** -0.5, layout=layout, hidden_size=16)
    builder.function("main", (query, key, value, cache), (result, state))
    graph = ir.verify_module(builder.build(entry="main"))
    evaluator = TorchEvaluator(DictWeightResolver({}))

    def step(q, k, v, state):
        return evaluator.run(graph, {"q": q, "k": k, "v": v, "state": state})

    return step


def test_two_decode_steps_read_history_and_update_the_same_cache():
    config = PagedAttentionStateConfig(1, 1, 8, block_size=2, num_blocks=2)
    state = create_paged_attention_state(config)
    step = _decode_step(config)
    q = torch.zeros((1, 2, 8), dtype=torch.bfloat16)
    k = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    first = torch.arange(8, dtype=torch.bfloat16).reshape(1, 1, 8)
    second = first + 16
    out1, returned1 = step(q, k, first, state)
    out2, returned2 = step(q, k, second, state)

    assert torch.equal(out1, first.expand_as(out1))
    assert torch.equal(out2, ((first + second) / 2).expand_as(out2))
    assert returned1 is state and returned2 is state
    assert state.sequence_length == 2


def test_paged_attention_weights_match_explicit_cached_attention():
    config = PagedAttentionStateConfig(1, 1, 8, block_size=1, num_blocks=2)
    state = create_paged_attention_state(config)
    step = _decode_step(config)
    generator = torch.Generator().manual_seed(9)
    query = torch.randn((1, 2, 8), generator=generator).bfloat16()
    keys = torch.randn((2, 1, 8), generator=generator).bfloat16()
    values = torch.randn((2, 1, 8), generator=generator).bfloat16()
    step(query, keys[:1], values[:1], state)
    output, _ = step(query, keys[1:], values[1:], state)
    logits = query[0].float() @ keys[:, 0].float().T * 8 ** -0.5
    expected = (logits.softmax(-1).bfloat16() @ values[:, 0]).unsqueeze(0)
    torch.testing.assert_close(output, expected, atol=0.01, rtol=0.01)
