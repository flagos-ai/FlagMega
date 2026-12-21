# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from flagmega.errors import IRSchemaError
from flagmega.evaluator.providers.nn.residual import (
    evaluate_gate_dot_rows,
    evaluate_gated_attention_rows,
    evaluate_query_norm_rope_rows,
)
from flagmega.ir import DType, TensorType, VectorType, tensor_type
from flagmega.ir.ops.nn.residual.token_rows import GateDotRows, GatedAttentionRows, QueryNormRopeRows

TOKENS, HEADS, WIDTH, LANES = 16, 8, 256, 8
VECTOR = TensorType(VectorType(DType.FLOAT32, (LANES,)), (TOKENS, HEADS, WIDTH // LANES))
PROJECTION = tensor_type("float32", (TOKENS, 2 * HEADS * WIDTH))


def _inputs(*types):
    return tuple(SimpleNamespace(id=str(index), type=value) for index, value in enumerate(types))


def _context(inputs):
    return SimpleNamespace(torch=torch, module=SimpleNamespace(node_map={node.id: node for node in inputs}))


def _evaluate(op, evaluator, inputs, attrs, arguments):
    node = SimpleNamespace(inputs=tuple(value.id for value in inputs), attrs=attrs, type=op.infer_type(inputs, attrs))
    return node.type, evaluator(op, node, arguments, _context(inputs))


def test_query_rows_equal_the_separate_norm_and_rotation():
    attrs = {"heads": HEADS, "lanes": LANES, "epsilon": 1e-6, "rotary_dim": 64}
    rotation = tensor_type("float32", (TOKENS, 1, 64))
    inputs = _inputs(PROJECTION, tensor_type("float32", (WIDTH,)), rotation, rotation)
    projection, scale = torch.randn(TOKENS, 2 * HEADS * WIDTH), torch.rand(WIDTH)
    angle = torch.rand(TOKENS, 1, 32).repeat(1, 1, 2)
    result_type, result = _evaluate(
        QueryNormRopeRows, evaluate_query_norm_rope_rows, inputs, attrs, (projection, scale, angle.cos(), angle.sin())
    )
    assert result_type == VECTOR
    query = projection.view(TOKENS, HEADS, 2, WIDTH)[:, :, 0]
    expected = query / (query.square().mean(-1, keepdim=True) + 1e-6).sqrt() * scale
    low, high = expected[..., :32].clone(), expected[..., 32:64].clone()
    cosine, sine = angle.cos()[..., :32], angle.sin()[..., :32]
    expected[..., :32], expected[..., 32:64] = low * cosine - high * sine, high * cosine + low * sine
    torch.testing.assert_close(result.reshape(TOKENS, HEADS, WIDTH), expected)


def test_gated_rows_take_the_gate_half():
    inputs = _inputs(VECTOR, PROJECTION)
    attention, projection = torch.randn(TOKENS, HEADS, WIDTH // LANES, LANES), torch.randn(TOKENS, 2 * HEADS * WIDTH)
    result_type, result = _evaluate(
        GatedAttentionRows, evaluate_gated_attention_rows, inputs, {}, (attention, projection)
    )
    assert result_type == tensor_type("float16", (TOKENS, HEADS * WIDTH))
    gate = projection.view(TOKENS, HEADS, 2, WIDTH)[:, :, 1].sigmoid()
    assert torch.equal(result, (attention.flatten(2) * gate).flatten(1).half())


def test_gate_dot_is_one_product_per_token():
    inputs = _inputs(tensor_type("float32", (TOKENS, 64)), tensor_type("float32", (1, 64)))
    value, weight = torch.randn(TOKENS, 64), torch.randn(1, 64)
    result_type, result = _evaluate(GateDotRows, evaluate_gate_dot_rows, inputs, {}, (value, weight))
    assert result_type == tensor_type("float32", (TOKENS, 1))
    torch.testing.assert_close(result, (value @ weight.T).sigmoid())
    with pytest.raises(IRSchemaError):
        GateDotRows.infer_type(_inputs(tensor_type("float32", (12, 64)), tensor_type("float32", (1, 64))), {})
