# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import torch.nn.functional as torch_f

from flagmega import ir
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.models.qwen_image_21 import sequence_attention
from flagmega.ir.schemas.shape_bucket import DECLARATION_SCHEMA_V2
from flagmega.compiler.core.passes import refine_shape_bucket

HEAD_DIM = 128
KV_HEADS = 4
BUCKETS = (
    ("decode", 1, 1, (1,)),
    ("short", 2, 32, (3, 17)),
    ("long", 33, 512, (65, 137)),
)


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def _decoder_module(hidden, intermediate):
    class Decoder(ir.Module):
        def forward(self):
            tokens = ir.DimVar("tokens", 1, 512)
            heads = hidden // HEAD_DIM
            inputs = {
                "query": (tokens, heads, HEAD_DIM),
                "key": (tokens, KV_HEADS, HEAD_DIM),
                "value": (tokens, KV_HEADS, HEAD_DIM),
                "residual": (tokens, hidden),
                "gate_weight": (intermediate, hidden),
                "up_weight": (intermediate, hidden),
                "down_weight": (hidden, intermediate),
            }
            nodes = {
                name: self.input(name, ir.tensor_type("bfloat16", shape), id=name) for name, shape in inputs.items()
            }

            attention = sequence_attention(nodes["query"], nodes["key"], nodes["value"],
                                                   causal=True, name="attention")
            attention_rows = ir.F.tensors.reshape(attention, (tokens, hidden), name="attention_rows")
            mlp_input = ir.F.math.add(nodes["residual"], attention_rows, name="mlp_input")
            gate = ir.F.math.matmul(mlp_input, nodes["gate_weight"], transpose_b=True, name="gate")
            up = ir.F.math.matmul(mlp_input, nodes["up_weight"], transpose_b=True, name="up")
            activated = ir.F.math.mul(ir.F.math.silu(gate), up, name="activated")
            mlp = ir.F.math.matmul(activated, nodes["down_weight"], transpose_b=True, name="mlp")
            decoder = ir.F.math.add(mlp_input, mlp, name="decoder")
            self.function("main", tuple(nodes.values()), (attention, mlp, decoder))

    declaration = {
        "schema": DECLARATION_SCHEMA_V2,
        "enable": True,
        "variables": {"tokens": {"min": 1, "max": 512}},
        "buckets": [{"id": name, "ranges": {"tokens": [low, high]}} for name, low, high, _ in BUCKETS],
    }
    return Decoder(dialect="high_level", stage="imported", entry="main",
                   metadata={"shape_bucket": declaration}).build()


def _reference(inputs):
    query, key, value = (inputs[name].transpose(0, 1)[None] for name in ("query", "key", "value"))
    group = query.size(1) // key.size(1)
    key = key.repeat_interleave(group, dim=1).float()
    value = value.repeat_interleave(group, dim=1).float()
    logits = (query.float() @ key.transpose(-2, -1)) * HEAD_DIM ** -0.5
    mask = torch.ones_like(logits, dtype=torch.bool).triu(1)
    attention = (logits.masked_fill(mask, -torch.inf).softmax(-1) @ value)
    attention = attention[0].transpose(0, 1).bfloat16().contiguous()
    rows = inputs["residual"] + attention.flatten(1)
    gate = torch_f.silu(torch_f.linear(rows, inputs["gate_weight"]))
    up = torch_f.linear(rows, inputs["up_weight"])
    mlp = torch_f.linear(gate * up, inputs["down_weight"])
    return attention, mlp, rows + mlp


@pytest.mark.parametrize(("hidden", "intermediate"), [(2560, 6912), (3584, 9216)])
def test_decoder_generalizes_across_unseen_shapes_and_ragged_tokens(hidden, intermediate):
    source = ir.verify_module(_decoder_module(hidden, intermediate), expected_stage="imported",
                              expected_dialect="high_level")
    assert source.node_map["query"].type.shape[0] == ir.DimVar("tokens", 1, 512)
    generator = torch.Generator().manual_seed(0)
    weights = {
        name: (torch.randn(shape, generator=generator) * shape[1] ** -0.5).bfloat16()
        for name, shape in {
            "gate_weight": (intermediate, hidden),
            "up_weight": (intermediate, hidden),
            "down_weight": (hidden, intermediate),
        }.items()
    }
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for bucket, low, high, token_counts in BUCKETS:
        refined = ir.verify_module(refine_shape_bucket(source, bucket=bucket),
                                   expected_stage="imported", expected_dialect="high_level")
        expected_tokens = ir.DimConst(low) if low == high else ir.DimVar("tokens", low, high)
        for name in ("query", "key", "value", "residual", "attention", "activated", "mlp", "decoder"):
            assert refined.node_map[name].type.shape[0] == expected_tokens, (bucket, name)

        for tokens in token_counts:
            inputs = {
                **weights,
                "query": torch.randn(tokens, hidden // HEAD_DIM, HEAD_DIM, generator=generator).bfloat16(),
                "key": torch.randn(tokens, KV_HEADS, HEAD_DIM, generator=generator).bfloat16(),
                "value": torch.randn(tokens, KV_HEADS, HEAD_DIM, generator=generator).bfloat16(),
                "residual": torch.randn(tokens, hidden, generator=generator).bfloat16(),
            }
            expected = _reference(inputs)
            actual = evaluator.run(refined, inputs)
            assert all(torch.isfinite(output).all() for output in actual)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            torch.testing.assert_close(actual, evaluator.run(source, inputs), atol=0, rtol=0)
