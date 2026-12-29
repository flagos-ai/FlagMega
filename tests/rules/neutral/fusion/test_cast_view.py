# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton.layout.fusion import fusion_rules
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.passes.core.rewriter import DataflowPass
from tests.devices import is_nvidia_sm90


def test_numeric_bit_reinterpretation_is_not_commuted():
    from flagmega.compiler.core.rewrite.algebraic.commute_cast_view import commute_cast_view_rules

    class Graph(fm.Module):

        def forward(self):
            x = self.input("x", fm.tensor_type("bfloat16", (8, )), id="x")
            wide = fm.F.tensors.cast(x, "float32", name="wide")
            bits = fm.F.tensors.bitcast(wide, "int32", name="bits")
            self.function("main", (x, ), (bits, ))

    source = Graph(dialect="nn", stage="distribute", entry="main").build()
    assert DataflowPass("Commute", commute_cast_view_rules(), rewrite_constants=False).run(source) == source
