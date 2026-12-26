# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit four-partial K32 order survives typed IR without changing defaults."""

from dataclasses import replace

import pytest

from flagmega import ir as fm
from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.ops.math.matmul import MatMul, matmul_value
from flagmega.ir.tir.serde_verify.serialization import tir_from_data, tir_to_data
from flagmega.passes.vectorize.rules.matmul import VectorizeMatMul

ORDER = "split_k4_k32_mma_k16_pairtree"


def node(name, kind):
    return fm.Node(name, "builtin.var", (), kind, attrs={"name": name})


def operands(k=128, dtype="bfloat16", packed=False):
    lhs = node("lhs", fm.tensor_type(dtype, (32, k)))
    if packed:
        rhs = node("rhs", fm.tensor_type(fm.vector_type(dtype, (8, 2, 8)), (k // 16, 8)))
        none = fm.Node("none", "builtin.none", (), fm.NoneType())
        return lhs, rhs, none, none
    return lhs, node("rhs", fm.tensor_type(dtype, (64, k)))


@pytest.mark.parametrize("k", [0, 64, 192, "K"])
def test_split_order_requires_complete_static_scalar_k128(k):
    with pytest.raises(IRSchemaError, match="K128"):
        MatMul.prepare(operands(k), {"transpose_b": True, "reduction_order": ORDER})


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_split_order_requires_bf16(dtype):
    with pytest.raises(IRSchemaError, match="BF16"):
        MatMul.prepare(operands(dtype=dtype), {"transpose_b": True, "reduction_order": ORDER})


def test_new_order_vectorization_validates_logical_k_not_packed_group_count():
    lhs, rhs = operands()
    prepared = MatMul.prepare((lhs, rhs), {"transpose_b": True, "reduction_order": ORDER})
    result = fm.Node("result", MatMul.op_name, (lhs.id, rhs.id), prepared.result_type, prepared.effect, prepared.attrs)
    module = fm.IRModule(dialect="hl", stage="imported", nodes=(lhs, rhs, result),
                         functions=(fm.Function("main", (lhs.id, rhs.id), (result.id, )), ), entry="main")
    rule = VectorizeMatMul()
    candidates = rule.candidates(result, module)
    assert {c.parameters["kind"] for c in candidates} == {"n", "mn", "mkn"}
    for candidate in candidates:
        rewritten = rule.rewrite(result, module, candidate)
        compute = next(n for n in rewritten.prefix_nodes if n.op == "math.vectorized_matmul")
        assert compute.attrs["reduction_order"] == ORDER


@pytest.mark.parametrize("order", [None, "relaxed", "mma_k16"])
def test_old_ir_defaults_are_unchanged(order):
    attrs = {} if order is None else {"reduction_order": order}
    normalized = MatMul.normalize_attrs(attrs)
    assert normalized.get("reduction_order") == ("mma_k16" if order == "mma_k16" else None)


def test_expert_normalizer_does_not_silently_accept_split_order():
    from flagmega.ir.ops.nn.moe.sparse_experts_common import normalize_projection_order
    with pytest.raises(IRSchemaError, match="reduction_order"):
        normalize_projection_order({"reduction_order": ORDER})


def test_exact_evaluation_does_not_enter_torch_gemm():
    with pytest.raises(EvaluationError, match="exact.*split|split.*exact"):
        matmul_value(None, None, None, None, reduction_order=ORDER)


def _logical_weight_module():

    class Module(fm.Module):

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 128)), id="lhs")
            rhs = self.weight("rhs", fm.tensor_type("bfloat16", (64, 128)), source="memory", key="rhs", id="rhs")
            result = fm.F.math.matmul(lhs, rhs, transpose_b=True, reduction_order=ORDER, name="result")
            self.function("main", (lhs, ), (result, ))

    return Module(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize("invalid", ["partial", "Ksplit"])
def test_scalar_packed_intermediate_rejects_incomplete_weights(invalid):
    definition = fm.get_definition("math.packed_dense_matmul")
    placement = fm.Placement((2, 2), "yx", "bb")
    b = fm.SBP.broadcast()
    lhs = node("lhs", fm.DistributedType(fm.tensor_type("bfloat16", (1, 128)), (b, b), placement))
    policies = (fm.SBP.split_contiguous((0, ), 1), b, b, b) if invalid == "Ksplit" else (b, ) * 4
    rhs = node(
        "rhs",
        fm.DistributedType(fm.tensor_type("bfloat16", (8, 2, 2, 64)), policies, placement, partial=fm.SBP.partial(
            (0, )) if invalid == "partial" else None))
    with pytest.raises(IRSchemaError, match="partial|K-sharded"):
        definition.prepare((lhs, rhs), {"reduction_order": ORDER})
