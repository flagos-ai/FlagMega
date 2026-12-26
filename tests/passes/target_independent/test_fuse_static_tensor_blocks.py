# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir
from flagmega.evaluator.backends.torch_backend import DictWeightResolver, TorchEvaluator
from flagmega.ir import F
from flagmega.ir.functional import construction_scope
from flagmega.passes.core import target_independent


@pytest.mark.parametrize("interleaved", (True, False))
@pytest.mark.parametrize("fuse_prefix", (False, True))
def test_qk_fusion_orders_prefix_concat_after_late_query(interleaved, fuse_prefix):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    key = builder.var("key", ir.tensor_type("bfloat16", (3, 1, 10)))
    prefix = builder.var("prefix", ir.tensor_type("bfloat16", (2, 1, 10)))
    value = builder.var("value", key.type if fuse_prefix else ir.tensor_type("bfloat16", (5, 1, 10)))
    prefix_value = builder.var("prefix_value", prefix.type) if fuse_prefix else None
    query = builder.var("query", ir.tensor_type("bfloat16", (3, 2, 10)))
    weight = builder.var("weight", ir.tensor_type("bfloat16", (10,)))
    table = builder.var("table", ir.tensor_type("float32", (3, 2, 5)))

    with construction_scope(builder):
        def normalize_rotate(source):
            norm = F.nn.row_normalize(source, weight, mode="rms", epsilon=1e-6, weight_offset=0.25,
                                      round_before_weight=interleaved)
            return F.nn.rotary_pairs(norm, table, interleaved=interleaved, round_products=not interleaved)

        rotated_key = normalize_rotate(key)
        keys = F.tensors.concat(prefix, rotated_key, axis=0)
        late_query = F.math.add(query, query)
        rotated_query = normalize_rotate(late_query)
        values = F.tensors.concat(prefix_value, value, axis=0) if fuse_prefix else value
        attention = F.nn.sequence_attention(rotated_query, keys, values)
        parameters = [key, prefix, value, query, weight, table]
        if fuse_prefix:
            parameters.append(prefix_value)
        builder.function("main", parameters, [attention, rotated_key, rotated_query])

    module = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(module)
    qk, = (node for node in fused.nodes if node.op == "nn.qk_rms_norm_rope")
    assert qk.type.fields == (query.type, key.type)
    positions = {node.id: i for i, node in enumerate(fused.nodes)}
    assert positions[late_query.id] < positions[qk.id] < positions[rotated_key.id]
    if fuse_prefix:
        fused_attention = fused.node_map[attention.id]
        assert fused_attention.inputs == (rotated_query.id, rotated_key.id, value.id, prefix.id, prefix_value.id)
        assert all(fused.node_map[item].inputs == (qk.id,) for item in fused_attention.inputs[:2])
        assert not any(node.op in {"tensors.concat", "tensors.slice"} for node in fused.nodes)
    else:
        assert positions[rotated_key.id] < positions[keys.id]
    generator = torch.Generator().manual_seed(35)
    inputs = {node.attrs["name"]: torch.randn(tuple(d.fixed_value for d in node.type.shape), generator=generator)
              .to(torch.float32 if node.id == table.id else torch.bfloat16) for node in parameters}
    torch.testing.assert_close(TorchEvaluator(DictWeightResolver({})).run(fused, inputs), TorchEvaluator(DictWeightResolver({})).run(module, inputs), atol=0, rtol=0)


def test_scaled_norm_with_silu_preserves_the_activation():
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    x = builder.var("x", ir.tensor_type("bfloat16", (3, 10)))
    scale = builder.var("scale", ir.tensor_type("bfloat16", (10,)))
    with construction_scope(builder):
        norm = F.nn.row_normalize(x, mode="layer", epsilon=1e-5, apply_silu=True)
        output = F.math.mul(norm, F.tensors.broadcast_to(scale, shape=(3, 10)))
        builder.function("main", [x, scale], [output])

    original = builder.build(entry="main")
    fused = target_independent.decompose_complex_ops(original)
    assert fused.node_map[norm.id].attrs["apply_silu"] is True
