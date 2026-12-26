# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from tests.compiler_host import packing_candidates, vectorized_graph
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator


def _module(output_data_type=None):

    class Projection(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 64)), id="lhs")
            rhs = self.weight(
                "rhs",
                fm.tensor_type("bfloat16", (64, 128)),
                source="memory",
                key="rhs",
                id="rhs",
            )
            output = fm.F.math.matmul(lhs, rhs, output_data_type=output_data_type, name="output")
            self.function("main", (lhs, ), (output, ))

    return Projection().build()


def test_auto_packing_matches_vectorized_owner_and_keeps_stable_root_selection_id():
    proposed = packing_candidates(Compiler(), _module())
    compute = proposed.node_map["output.vectorized.compute"]
    point = next(point for point in proposed.selection_points if point.id == "packing.output")

    assert compute.op == "math.vectorized_matmul"
    assert point.owner == compute.id
    assert point.default_candidate == "packing.k_major_n8_k16"
    assert next(candidate for candidate in point.candidates
                if candidate.id == point.default_candidate).facts["preserves_vectorized_result"]
