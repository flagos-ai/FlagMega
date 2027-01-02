# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.ir.ops.math.div import Div
from flagmega.ir.ops.math.sigmoid import Sigmoid
from flagmega.ir.ops.tests.primitive_helpers import evaluate, primitive_module


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_div_and_sigmoid_preserve_result_rounding(dtype):
    value = torch.linspace(-9, 9, 24).reshape(3, 8).to(dtype)
    denominator = torch.linspace(1, 4, 24).reshape(3, 8).to(dtype)
    torch.testing.assert_close(evaluate(Div, (value, denominator)), value / denominator, rtol=0, atol=0)
    torch.testing.assert_close(evaluate(Sigmoid, (value, )), value.float().sigmoid().to(dtype), rtol=0, atol=0)


def test_div_broadcasts_fp32_rows_and_rejects_incompatible_shapes():
    lhs = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    rhs = torch.tensor([[1.0], [2.0]])
    torch.testing.assert_close(evaluate(Div, (lhs, rhs)), lhs / rhs, rtol=0, atol=0)
    with pytest.raises(IRSchemaError, match="broadcast"):
        primitive_module(Div, (fm.tensor_type("float32", (2, 4)), fm.tensor_type("float32", (2, 3))))
