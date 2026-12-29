# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir as fm
from flagmega.compiler import Compiler
from flagmega.compiler.core.selection import override_plan


def _elementwise_module(op: str) -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("bfloat16", (3, 17))
    lhs = builder.var("lhs", value_type, id="lhs")
    inputs = (lhs, )
    if op in {"math.add", "math.mul"}:
        rhs = builder.var("rhs", value_type, id="rhs")
        inputs = (lhs, rhs)
    output = builder.call(op, inputs, value_type, id="output")
    builder.function("main", inputs, (output, ))
    return builder.build(entry="main")


def _matmul_module() -> fm.IRModule:
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    lhs_type = fm.tensor_type("bfloat16", (1, 128))
    rhs_type = fm.tensor_type("bfloat16", (128, 128))
    output_type = fm.tensor_type("bfloat16", (1, 128))
    lhs = builder.var("lhs", lhs_type, id="lhs")
    rhs = builder.var("rhs", rhs_type, id="rhs")
    output = builder.call(
        "math.matmul",
        (lhs, rhs),
        output_type,
        id="output",
        attrs={"transpose_a": False, "transpose_b": False},
    )
    builder.function("main", (lhs, rhs), (output, ))
    return builder.build(entry="main")


@pytest.mark.parametrize("op", ["math.add", "math.mul", "math.silu"])
def test_ftt_target_publishes_rank_parameterized_elementwise_layouts(op):
    proposed = Compiler().compile(_elementwise_module(op), stop_after="plan-layout").module
    point = next(value for value in proposed.selection_points if value.id == "vectorization.output")
    assert {candidate.id
            for candidate in point.candidates} == {
                "vectorization.scalar",
                "vectorization.axes_0",
                "vectorization.last_axis",
            }
