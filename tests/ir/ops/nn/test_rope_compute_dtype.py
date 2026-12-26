# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""reference RoPE computes in FP32 and rounds only its final result."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.attention.rope import RoPE
from tests.ir.ops.primitive_helpers import evaluate, primitive_module


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("table_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rotary", [16, 24])
def test_rope_promotes_mixed_operands_without_product_rounding(dtype, table_dtype, rotary):
    generator = torch.Generator().manual_seed(713)
    value = torch.randn((2, 3, 24), generator=generator).to(dtype)
    cos = torch.randn((2, 1, rotary), generator=generator).to(table_dtype)
    sin = torch.randn((2, 1, rotary), generator=generator).float()
    prefix = value[..., :rotary].float()
    rotated = torch.cat((-prefix[..., rotary // 2:], prefix[..., :rotary // 2]), dim=-1)
    expected = torch.cat(((prefix * cos.float() + rotated * sin.float()).to(dtype), value[..., rotary:]), dim=-1)
    actual = evaluate(RoPE, (value, cos, sin), rotary_dim=rotary)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
