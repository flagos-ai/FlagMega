# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.nn.moe.sparse_experts_combine import SparseExpertsCombine
from flagmega.passes.core.rewriter import DataflowPass
from flagmega.passes.distributed.policy import lower_vectorization_contracts
from flagmega.passes.vectorize.rules.propagation import propagation_rules
from tests.codegen.triton.kernels.sparse_experts.helpers import operand_types, values_for


def make_module(lanes, axes, *, shared=False, already_vector=False, generated=False):

    class Module(fm.Module):

        def forward(self):
            types = operand_types()
            inputs = tuple(
                self.input(parameter.name, types[parameter.name])
                for parameter in SparseExpertsCombine.input_parameters)
            down = fm.F.nn.sparse_experts_combine(
                *inputs, round_weighted_output=True,
                output_dtype=fm.vector_type("bfloat16", 2) if already_vector else "bfloat16", name="down")
            pack = fm.F.tensors.pack(
                down, lanes=lanes, axes=axes, name="pack",
                metadata={"vectorization_internal": True, "vectorization_root": "pack"} if generated else None)
            self.function("main", inputs, (pack, down) if shared else (pack, ))

    return Module(dialect="nn", stage="typed", entry="main").build()


def test_sparse_expert_rule_is_in_the_auto_vectorize_propagation_set():
    assert "VectorizeSparseExpertsPropagation" in {rule.name for rule in propagation_rules()}
