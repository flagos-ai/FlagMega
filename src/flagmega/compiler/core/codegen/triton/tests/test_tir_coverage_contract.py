# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.lowering import TritonTirLoweringPolicy
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.errors import IRVerificationError
from flagmega.compiler.targets import NvidiaSm90Target


def _unary_module(op: str) -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    value_type = fm.tensor_type("float32", (16, ))
    value = builder.var("value", value_type, id="value")
    if op == "tensors.cast":
        result = builder.call(op, (value, ), value_type, id="result", attrs={"dtype": "float32"})
    else:
        result = builder.call(op, (value, ), value_type, id="result")
    builder.function("main", (value, ), (result, ))
    return builder.build(entry="main")


@pytest.mark.parametrize("op,variant", [
    ("math.silu", "silu"),
    ("tensors.cast", "cast"),
])
def test_portable_elementwise_candidates_have_real_generic_templates(op, variant):
    proposed = NvidiaSm90Target().tir_selection_policy.propose(_unary_module(op), NvidiaSm90Target())
    point = next(point for point in proposed.selection_points if point.id == "tir.result")
    candidate = point.candidates[0]

    assert candidate.id == f"tir.elementwise.{variant}.scalar"
    assert candidate.facts["portable_triton"] is True
    assert "requires" not in candidate.facts
    assert TritonTemplateRegistry().resolve(KernelTemplateSpec("elementwise", variant, "nvidia",
                                                               "sm90")) == f"kernels/elementwise/elementwise/{variant}.py.jinja"


def test_lowering_rejects_unreviewed_op_instead_of_fabricating_generic_kernel():
    builder = fm.IRBuilder(dialect="high_level", stage="distribute")
    value_type = fm.tensor_type("float32", (16, ))
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    result = builder.call("tensors.concat", (lhs, rhs), fm.tensor_type("float32", (32, )), id="result",
                          attrs={"axis": 0})
    builder.function("main", (lhs, rhs), (result, ))
    module = builder.build(entry="main")

    with pytest.raises(IRVerificationError, match="No reviewed Triton TIR candidate.*tensors.concat"):
        TritonTirLoweringPolicy().lower(module, NvidiaSm90Target())
