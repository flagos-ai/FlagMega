# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit four-partial K32 order survives typed IR without changing defaults."""

import pytest

from flagmega import ir as fm
from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.ops.math.matmul import MatMul, matmul_value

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


@pytest.mark.parametrize("order", [None, "relaxed", "mma_k16"])
def test_old_ir_defaults_are_unchanged(order):
    attrs = {} if order is None else {"reduction_order": order}
    normalized = MatMul.normalize_attrs(attrs)
    assert normalized.get("reduction_order") == ("mma_k16" if order == "mma_k16" else None)


def test_exact_evaluation_does_not_enter_torch_gemm():
    with pytest.raises(EvaluationError, match="exact.*split|split.*exact"):
        matmul_value(None, None, None, None, reduction_order=ORDER)
