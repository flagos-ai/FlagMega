# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""A rounding boundary may move into its owner only with a complete proof."""

from math import prod

import pytest
import torch
from flagmega import ir as fm
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.passes.functions.canonicalize_reduction_rounding import fuse_materialized_reduction_rounding


def values(module):
    generator = torch.Generator().manual_seed(20261018)
    result = {}
    for identity in module.function_map[module.entry].parameters:
        kind = fm.logical_type(module.node_map[identity].type)
        shape = tuple(d.fixed_value for d in kind.shape) + tuple(getattr(kind.dtype, "lanes", ()))
        dtype = getattr(kind.dtype, "elem_type", kind.dtype).value
        result[identity] = torch.randn(shape, generator=generator).to(getattr(torch, dtype))
    return result


def test_two_owner_local_values_are_a_real_rounding_counterexample():
    inputs = torch.tensor([[1.0, 1 / 256], [-1.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=torch.bfloat16)
    correct = inputs.float().sum(1).sum().bfloat16()
    early = inputs.float().sum(1).bfloat16().float().sum().bfloat16()
    assert correct.item() == 1 / 256 and early.item() == 0.0
