# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir as fm
from flagmega.passes.tir import find_norm_consumer_matches


def _norm_glu_boundary(*, extra_user: bool = False):

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="plan-layout", entry="main")

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, 128)), id="value")
            scale = self.input("scale", fm.tensor_type("bfloat16", (128, )), id="scale")
            gate = self.input("gate", fm.tensor_type("bfloat16", (64, 128)), id="gate")
            up = self.input("up", fm.tensor_type("bfloat16", (64, 128)), id="up")
            norm = fm.F.nn.rms_norm(value, scale, epsilon=1e-6, weight_bias=0.0, name="norm")
            output = fm.F.nn.dense_matmul_glu(norm, gate, up, name="glu")
            outputs = [output]
            if extra_user:
                outputs.append(fm.F.math.add(norm, norm, name="extra"))
            self.function("main", (value, scale, gate, up), tuple(outputs))

    return Graph().build()


def test_norm_consumer_match_captures_weight_and_rounding_contract():
    match = find_norm_consumer_matches(_norm_glu_boundary())["glu"]

    assert match.producer == "norm"
    assert match.consumer == "glu"
    assert match.weight == "scale"
    assert match.epsilon == 1e-6
    assert match.weight_bias == 0.0


def test_norm_consumer_match_rejects_a_second_norm_reader():
    assert find_norm_consumer_matches(_norm_glu_boundary(extra_user=True)) == {}
