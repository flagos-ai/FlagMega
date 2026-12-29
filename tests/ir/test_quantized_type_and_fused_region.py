# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, replace

import pytest

from flagmega import ir
from flagmega.errors import IRSchemaError, IRVerificationError
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir import F
from flagmega.ir.functional import construction_scope
from flagmega.ir.schemas.schema_codec import versioned_schema
from flagmega.ir.types.dim_expr import iter_dim_vars, substitute_dim

ENCODINGS = ("q4_0", "q4_1", "q5_0", "iq4_nl", "q4_k", "q5_k", "q6_k", "iq4_xs", "q8_0", "q8_1", "nvfp4", "block_fp8", "int4_gs32")


def _module(build):
    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    with construction_scope(builder):
        params, outputs = build(builder)
    builder.function("main", params, outputs)
    return ir.verify_module(builder.build(entry="main"))


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_quantized_type_round_trip(encoding, tmp_path):
    dimension = ir.dim("rows", 1, 7)
    layout = ir.StorageLayout("tiled_panel", (4, 32), 4, 64)
    tensor = ir.quantized_tensor_type("bfloat16", (dimension, 256), encoding, layout)
    assert list(iter_dim_vars(tensor)) == [dimension]
    assert substitute_dim(tensor, {"rows": 3}) == replace(tensor, shape=(ir.dim(3), ir.dim(256)))
    assert ir.type_from_data(tensor.to_data()) == tensor
    assert tensor.encoding.name == encoding
    assert set(ir.registered_quant_encodings()) == set(ENCODINGS)

    def build(builder):
        value = builder.var("value", tensor)
        return (value,), (F.tensors.dequantize(value),)

    module = _module(build)
    path = tmp_path / "quantized.py"
    ir.emit_module(module, path)
    assert ir.load_module(path).semantic_hash == module.semantic_hash


def _fused_body():
    def build(builder):
        lhs = builder.var("lhs", ir.tensor_type("float32", [2, 4]))
        rhs = builder.var("rhs", lhs.type)
        added = F.math.add(lhs, rhs, name="sum")
        return (lhs, rhs), (F.math.silu(added, name="activation"), added)

    graph = _module(build)
    function = graph.functions[0]
    return graph, ir.InlineRegion(ir.Region("epilogue", function.parameters, function.outputs), graph.nodes)


def test_fused_region_is_exact_and_serializes(tmp_path):
    torch = pytest.importorskip("torch")
    unfused, body = _fused_body()

    def build(builder):
        lhs = builder.var("lhs", body.nodes[0].type)
        rhs = builder.var("rhs", lhs.type)
        fused = F.builtin.fused_region(lhs, rhs, region=body, pattern="elementwise_chain",
                                       schedule_hint={"tile": (2, 4)}, name="fused")
        return (lhs, rhs), tuple(F.tensors.get_items(fused, 0, 1))

    module = _module(build)
    path = tmp_path / "fused.py"
    ir.emit_module(module, path)
    reloaded = ir.load_module(path)
    assert reloaded.semantic_hash == module.semantic_hash
    assert ir.IRModule.from_data(module.to_data()).semantic_hash == module.semantic_hash
    assert "region @epilogue" in ir.text_source(module)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    inputs = {"lhs": torch.arange(8, dtype=torch.float32).reshape(2, 4), "rhs": torch.full((2, 4), -2.5)}
    for actual, expected in zip(evaluator.run(reloaded, inputs), evaluator.run(unfused, inputs), strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("defect", ["arity", "type", "dangling", "output"])
def test_fused_region_rejects_invalid_ssa(defect):
    _, body = _fused_body()
    lhs, rhs, *children = body.nodes
    if defect == "dangling":
        children[-1] = replace(children[-1], inputs=("missing",))
        body = replace(body, nodes=(lhs, rhs, *children))

    def build(builder):
        tensor = ir.tensor_type("float32", [1, 4]) if defect == "type" else lhs.type
        a, b = builder.var("a", tensor), builder.var("b", rhs.type)
        operands = (a,) if defect == "arity" else (a, b)
        fused = F.builtin.fused_region(*operands, region=body)
        if defect == "output":
            # An edited checkpoint can store a wrong result type.
            builder._nodes[-1] = replace(fused, type=a.type)
        return (a, b), (fused,)

    with pytest.raises((IRSchemaError, IRVerificationError)):
        _module(build)


@pytest.mark.parametrize("encoding", ENCODINGS)
def test_quantize_repack_and_dequantize(encoding, tmp_path):
    torch = pytest.importorskip("torch")

    def build(builder):
        value = builder.var("x", ir.tensor_type("float32", [2, 257]))
        quantized = F.tensors.quantize(value, encoding=encoding)
        layout = ir.StorageLayout("tiled_panel", tile_shape=(4, 32), alignment_bytes=32)
        packed = F.tensors.repack(quantized, layout=layout)
        dense = F.tensors.repack(value, layout=ir.StorageLayout("col_major"))
        assert packed.type.layout == layout
        return (value,), (F.tensors.dequantize(quantized), F.tensors.dequantize(packed), dense)

    module = _module(build)
    path = tmp_path / "transforms.py"
    ir.emit_module(module, path)
    module = ir.load_module(path)
    value = torch.linspace(-4.0, 4.0, 514).reshape(2, -1)
    direct, repacked, dense = TorchEvaluator(DictWeightResolver({})).run(module, {"x": value})
    assert torch.equal(direct, repacked)
    assert torch.equal(dense, value)
    assert dense.stride() == (1, 2)
    assert (direct - value).abs().mean() < 0.45


def test_quantized_matmul_matches_dequantization():
    torch = pytest.importorskip("torch")

    def build(builder):
        lhs = builder.var("lhs", ir.tensor_type("bfloat16", [3, 32]))
        rhs = builder.var("rhs", ir.tensor_type("float32", [4, 32]))
        quantized = F.tensors.quantize(rhs, encoding="q8_0")
        output = F.math.matmul(lhs, quantized, transpose_b=True, output_data_type="float32")
        return (lhs, rhs), (output, F.tensors.dequantize(quantized))

    module = _module(build)
    lhs = torch.arange(96, dtype=torch.bfloat16).reshape(3, 32) / 16
    rhs = torch.linspace(-1, 2, 128).reshape(4, 32)
    output, decoded = TorchEvaluator(DictWeightResolver({})).run(module, {"lhs": lhs, "rhs": rhs})
    assert torch.equal(output, lhs.float() @ decoded.T)


def test_sparse_index_select_respects_sequence_offsets_and_ties():
    torch = pytest.importorskip("torch")

    def build(builder):
        query = builder.var("query", ir.tensor_type("float32", [3, 2]))
        keys = builder.var("keys", ir.tensor_type("float32", [2, 3, 2]))
        offsets = builder.var("offsets", ir.tensor_type("int32", [3]))
        return (query, keys, offsets), (F.nn.sparse_index_select(query, keys, offsets, topk=2),)

    inputs = {
        "query": torch.tensor([[1., 0.], [1., 0.], [0., 1.]]),
        "keys": torch.tensor([[[1., 0.], [1., 1.], [0., 2.]], [[0., 2.], [2., -1.], [1., 0.]]]),
        "offsets": torch.tensor([0, 1, 3], dtype=torch.int32),
    }
    actual, = TorchEvaluator(DictWeightResolver({})).run(_module(build), inputs)
    assert actual.tolist() == [[0, 1], [1, 2], [0, 2]]


@pytest.mark.parametrize("quantized", [False, True])
def test_group_limited_moe(quantized):
    torch = pytest.importorskip("torch")

    def build(builder):
        x = builder.var("x", ir.tensor_type("float32", [2, 32]))
        bank = builder.var("bank", ir.tensor_type("float32", [4, 3, 32]))
        logits = builder.var("logits", ir.tensor_type("float32", [2, 4]))
        indices, weights = F.tensors.get_items(
            F.nn.moe_route(logits, topk=2, group_count=2, topk_group=1), 0, 1,
        )
        storage = F.tensors.quantize(bank, encoding="q8_0") if quantized else bank
        projected = F.nn.grouped_matmul(x, storage, indices)
        output = F.nn.moe_combine(projected, weights)
        decoded = F.tensors.dequantize(storage) if quantized else storage
        return (x, bank, logits), (output, indices, weights, decoded)

    logits = torch.tensor([[8., 1., 7., 6.], [2., 3., 4., 4.]])
    bank = torch.arange(384, dtype=torch.float32).reshape(4, 3, 32) / 128
    x = torch.stack((torch.arange(32, dtype=torch.float32), torch.ones(32)))
    out, indices, weights, decoded = TorchEvaluator(DictWeightResolver({})).run(
        _module(build), {"x": x, "bank": bank, "logits": logits},
    )
    expected_indices = torch.tensor([[0, 1], [2, 3]])
    expected_weights = logits.gather(-1, expected_indices).softmax(dim=-1)
    assert torch.equal(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)
    expected = torch.stack([
        sum((decoded[expert] @ x[row]) * weight for expert, weight in zip(experts, probs, strict=True))
        for row, (experts, probs) in enumerate(zip(expected_indices, expected_weights, strict=True))
    ])
    torch.testing.assert_close(out, expected)


def test_pointwise_traits_and_existing_costs():
    for op in ("add", "mul", "div", "exp", "sigmoid", "silu"):
        assert ir.get_definition(f"math.{op}").sharding_trait == "elementwise"
    add = ir.get_definition("math.add")
    assert add.inplace_input_parameters == (add.lhs,)
    assert ir.get_definition("math.mul").inplace_input_parameters == ()
    assert add.cost(ir.Node("node", "math.add", (), ir.tensor_type("float32", [2, 4]))).bytes_read == 64


def test_versioned_schema_checks_identity_and_rebuilds_nested_values():
    @versioned_schema("test.payload/v1")
    @dataclass(frozen=True)
    class Payload:
        shape: tuple[int, ...]
        label: str | None = None

    payload = Payload((1, 2))
    assert payload.to_data() == {"schema": "test.payload/v1", "shape": [1, 2], "label": None}
    assert Payload.from_data(payload.to_data()) == payload
    with pytest.raises(IRSchemaError, match="Expected schema"):
        Payload.from_data({"schema": "test.payload/v2", "shape": [1]})


def test_q8_0_reference_codes_and_scale():
    torch = pytest.importorskip("torch")

    def build(builder):
        value = builder.var("value", ir.tensor_type("float32", [1, 32]))
        compressed = F.tensors.quantize(value, encoding="q8_0")
        return (value,), (F.tensors.dequantize(compressed, dtype="float32"),)

    values = torch.tensor([127., -126.5, -1.5, -.5, 0., .5, 1.5] + [0.] * 25).reshape(1, 32)
    decoded, = TorchEvaluator(DictWeightResolver({})).run(_module(build), {"value": values})
    expected = torch.tensor([127., -127., -2., -1., 0., 1., 2.] + [0.] * 25).reshape(1, 32)
    assert torch.equal(decoded, expected)


def test_quantized_storage_pads_blocks_and_aligns_panels():
    from flagmega.abi.package.quant_abi import QuantizedStorageABI

    layout = ir.StorageLayout("tiled_panel", tile_shape=(4, 32), alignment_bytes=32)
    abi = QuantizedStorageABI((6, 65), ir.quant_encoding("q4_0"), layout)
    assert abi.panel_nbytes == 96
    assert abi.nbytes == 2 * 3 * 96
    assert replace(abi, shape=(0, 65)).nbytes == 0


def test_imported_dense_glu_uses_orthogonal_ops():
    from flagmega.compiler.core.importer.blocks.ffn import gated_projection
    from flagmega.compiler.ops.fused.fuse_regions import fuse_regions

    builder = ir.IRBuilder(dialect="high_level", stage="imported")
    value = builder.var("value", ir.tensor_type("bfloat16", (2, 4)))
    gate = builder.var("gate", ir.tensor_type("bfloat16", (8, 4)))
    up = builder.var("up", gate.type)
    output = gated_projection(builder, value, gate, up, ir.tensor_type("bfloat16", (2, 8)), name="ffn")
    builder.function("main", [value, gate, up], [output])
    module = builder.build(entry="main")
    assert output.op == "math.mul"
    assert [node.op for node in module.nodes if node.inputs] == [
        "math.matmul", "math.matmul", "math.silu", "math.mul",
    ]
    assert any(node.op == "builtin.fused_region" for node in fuse_regions(module).nodes)


def test_imported_scaled_projection_preserves_external_weight_scales():
    from flagmega.compiler.core.importer.blocks.ffn import scaled_projection

    torch = pytest.importorskip("torch")

    def build(builder):
        value = builder.var("value", ir.tensor_type("float32", (1, 4)))
        codes = builder.var("codes", ir.tensor_type("uint8", (2, 4)))
        scales = builder.var("scales", ir.tensor_type("float32", (2, 2)))
        result = scaled_projection(
            value, codes, scales, weight_block_n=1, weight_block_k=2, activation_quantization="none",
        )
        return (value, codes, scales), (result,)

    module = _module(build)
    output, = TorchEvaluator(DictWeightResolver({})).run(module, {
        "value": torch.tensor([[1., 2., 3., 4.]]),
        "codes": torch.tensor([[1, 2, 3, 4], [0, 1, 254, 3]], dtype=torch.uint8),
        "scales": torch.tensor([[1., 2.], [2., .5]]),
    })
    assert torch.equal(output, torch.tensor([[55., 7.]]))
    assert {node.op for node in module.nodes if node.inputs} == {"math.matmul", "tensors.quantize"}


def test_repack_moves_vector_lanes_between_logical_axes_and_storage():
    torch = pytest.importorskip("torch")

    def build(builder):
        value = builder.var("value", ir.tensor_type("float32", (4, 3)))
        packed = F.tensors.repack(value, lanes=2, axis=0)
        restored = F.tensors.repack(packed, axis=0)
        return (value,), (packed, restored)

    module = _module(build)
    value = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    packed, restored = TorchEvaluator(DictWeightResolver({})).run(module, {"value": value})
    assert packed.shape == (2, 3, 2)
    assert torch.equal(packed[0, 1], value[:2, 1])
    assert torch.equal(restored, value)


def test_dense_tensor_ops_round_trip_with_broadcast_distributed_operands(tmp_path):
    placement = ir.Placement(hierarchy=(2,), name="x", hierarchy_levels="b")
    broadcast_logits = ir.DistributedType(
        ir.tensor_type("float32", (1, 4)),
        (ir.SBP.broadcast(), ir.SBP.broadcast()),
        placement,
    )

    def build(builder):
        logits = builder.var("logits", broadcast_logits)
        routed = F.nn.moe_route(logits, topk=2)
        return (logits,), (routed,)

    module = _module(build)
    checkpoint = tmp_path / "distributed_route.py"
    ir.emit_module(module, checkpoint)
    reloaded = ir.load_module(checkpoint)
    assert reloaded.semantic_hash == module.semantic_hash
    out_node = reloaded.node_map[reloaded.functions[0].outputs[0]]
    assert isinstance(out_node.type, ir.TupleType)
    assert all(isinstance(field, ir.DistributedType) for field in out_node.type.fields)
