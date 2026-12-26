# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
import torch

from tests.compiler_host import packing_candidates
from flagmega.compiler import Compiler
from flagmega.evaluator import (
    DictWeightResolver,
    TorchEvaluator,
    materialize_constant_assets,
)
from flagmega.ir.ops.tensors.k_major import unpack_k_major_n8_k16_weight
from flagmega.passes.core.constants import FreezeConstantIslandsPass


def _dense_projection_module(*, n: int, k: int = 2048, with_logits: bool = False):

    class DenseProjection(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, k)), id="value")
            weight = self.weight(
                "weight",
                fm.tensor_type("bfloat16", (n, k)),
                source="memory",
                key="weight",
                id="weight",
            )
            output = fm.F.math.matmul(value, weight, transpose_b=True, name="projection")
            if with_logits:
                logits = fm.F.tensors.cast(output, fm.DType.FLOAT32, name="logits")
                token = fm.F.nn.greedy_sample(logits, name="token")
                self.function("main", (value, ), (logits, token))
            else:
                self.function("main", (value, ), (output, ))

    return DenseProjection().build()


def test_large_output_dense_projection_gets_shape_driven_k_major_candidate_after_vectorization():
    proposed = packing_candidates(Compiler(), _dense_projection_module(n=151936))

    point = next(point for point in proposed.selection_points if point.id == "packing.projection")
    projection = proposed.node_map[point.owner]

    assert projection.op == "math.vectorized_matmul"
    assert projection.metadata["vectorization_root"] == "projection"
    assert point.default_candidate == "packing.k_major_n8_k16"
    assert {candidate.id
            for candidate in point.candidates} == {
                "packing.logical",
                "packing.k_major_n8_k16",
            }


def test_small_output_dense_projection_keeps_pyftt_k_major_default():
    proposed = packing_candidates(Compiler(), _dense_projection_module(n=2048))
    point = next(point for point in proposed.selection_points if point.id == "packing.projection")

    assert point.default_candidate == "packing.k_major_n8_k16"
    assert proposed.selection_map[point.id].policy.startswith("pyftt-auto-packing/")
