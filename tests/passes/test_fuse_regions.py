# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir import F
from flagmega.ir.functional import construction_scope
from flagmega.passes.graph import FusionPolicy, fuse_regions


def _graph(pattern, *, expose=False):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    tokens = ir.dim("tokens", 1, 65)
    matrix = ir.tensor_type("float32", (tokens, 2560))
    with construction_scope(builder):
        x = builder.var("x", matrix)
        bias = builder.var("bias", ir.tensor_type("float32", (2560,)))
        if pattern == "matmul_epilogue":
            activation = builder.var("activation", ir.tensor_type("float32", (tokens, 6912)))
            weight = builder.var("weight", ir.tensor_type("float32", (2560, 6912)))
            params = (x, bias, activation, weight)
            projected = F.math.matmul(activation, weight, transpose_b=True)
            added = F.math.add(projected, x)
            result = F.nn.rms_norm(added, bias, epsilon=1e-6)
        elif pattern == "norm_quant":
            params = (x, bias)
            added = F.math.add(x, F.tensors.broadcast_to(bias, shape=matrix.shape))
            normalized = F.nn.rms_norm(added, bias, epsilon=1e-6)
            result = F.tensors.dequantize(F.tensors.quantize(normalized, encoding="q8_0"))
        else:
            params = (x, bias)
            added = F.math.add(x, F.tensors.broadcast_to(bias, shape=matrix.shape))
            result = F.tensors.cast(F.math.mul(F.math.sigmoid(added), x), "bfloat16")
    builder.function("main", params, (result, added) if expose else (result,))
    return ir.verify_module(builder.build(entry="main"))


@pytest.mark.parametrize("pattern", ["matmul_epilogue", "norm_quant", "elementwise_chain"])
@pytest.mark.parametrize("tokens", [1, 3, 17, 65])
def test_fusion_preserves_exact_ragged_results(pattern, tokens):
    torch = pytest.importorskip("torch")
    original = _graph(pattern)
    fused = fuse_regions(original)
    assert [node.attrs["pattern"] for node in fused.nodes if node.op == "builtin.fused_region"] == [pattern]
    assert fuse_regions(fused) is fused
    generator = torch.Generator().manual_seed(8)
    params = {node.attrs["name"]: torch.randn(
        tuple(dim.fixed_value if dim.is_fixed else tokens for dim in node.type.shape), generator=generator,
    ) for node in original.nodes if node.op == "builtin.var"}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected, = evaluator.run(original, params)
    actual, = evaluator.run(fused, params)
    assert torch.equal(actual, expected)


def test_exposed_intermediate_and_policy_gate():
    module = _graph("norm_quant", expose=True)
    fused = fuse_regions(module)
    region, = [node for node in fused.nodes if node.op == "builtin.fused_region"]
    assert [node.op for node in region.attrs["region"].nodes if node.op != "builtin.var"] == [
        "nn.rms_norm", "tensors.quantize",
    ]
    assert fuse_regions(module, policy=FusionPolicy(patterns=frozenset())) is module


def test_layer_norm_quantized_region_round_trips(tmp_path):
    torch = pytest.importorskip("torch")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    with construction_scope(builder):
        value = builder.var("value", ir.tensor_type("float32", (3, 17)))
        scale = builder.var("scale", ir.tensor_type("float32", (17,)))
        bias = builder.var("bias", scale.type)
        norm = F.nn.layer_norm(value, scale, bias, axis=-1, epsilon=1e-6, use_mean=True)
        output = F.tensors.dequantize(F.tensors.quantize(norm, encoding="q8_0"))
    builder.function("main", (value, scale, bias), (output,))
    graph = builder.build(entry="main")
    fused = fuse_regions(graph)
    assert any(node.op == "builtin.fused_region" for node in fused.nodes)
    checkpoint = tmp_path / "fused.py"
    ir.emit_module(fused, checkpoint)
    loaded = ir.load_module(checkpoint)
    assert loaded.semantic_hash == fused.semantic_hash
    inputs = {"value": torch.arange(51).reshape(3, 17).float(), "scale": torch.ones(17), "bias": torch.zeros(17)}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    assert torch.equal(evaluator.run(loaded, inputs)[0], evaluator.run(graph, inputs)[0])


def test_effect_barrier_prevents_crossing():
    from flagmega.evaluator import PagedAttentionStateConfig

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    with construction_scope(builder):
        value = builder.var("value", ir.tensor_type("float32", (1, 8)))
        q = builder.var("q", ir.tensor_type("float32", (1, 1, 8)))
        cache = builder.var("cache", PagedAttentionStateConfig(1, 1, 8, block_size=2, num_blocks=1).ref_type)
        layer = F.builtin.splat_const(ir.tensor_type("int32", ()), 0)
        first = F.math.sigmoid(value)
        attended = F.nn.paged_attention(q, cache, layer, scale=8 ** -0.5, layout=("seq", "head", "dim"), hidden_size=8)
        second = F.math.silu(first)
    builder.function("main", (value, q, cache), (second, attended))
    graph = builder.build(entry="main")
    assert fuse_regions(graph) is graph


def test_matmul_epilogue_preserves_internal_fanout_and_external_operand_order():
    torch = pytest.importorskip("torch")
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    with construction_scope(builder):
        value = builder.var("value", ir.tensor_type("float32", (3, 7)))
        weight = builder.var("weight", ir.tensor_type("float32", (5, 7)))
        residual = builder.var("residual", ir.tensor_type("float32", (3, 5)))
        projected = F.math.matmul(value, weight, transpose_b=True)
        added = F.math.add(residual, projected)
        result = F.math.mul(F.math.silu(added), added)
    builder.function("main", (value, weight, residual), (result,))
    module = builder.build(entry="main")
    fused = fuse_regions(module)
    region, = [node for node in fused.nodes if node.op == "builtin.fused_region"]
    assert region.attrs["pattern"] == "matmul_epilogue"
    assert not {projected.id, added.id} & fused.node_map.keys()
    inputs = {"value": torch.arange(21).reshape(3, 7).float() / 8,
              "weight": torch.arange(35).reshape(5, 7).float() / 16, "residual": torch.full((3, 5), -1.0)}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    assert torch.equal(evaluator.run(module, inputs)[0], evaluator.run(fused, inputs)[0])


def test_hardware_policy_uses_declared_quantization_support():
    from dataclasses import replace

    from flagmega.targets.core.hardware_model import load_hardware_model

    module = _graph("norm_quant")
    hardware = load_hardware_model("nvidia-sm120")
    assert fuse_regions(module, hardware) is not module
    assert fuse_regions(module, replace(hardware, quant_encodings=frozenset())) is module
