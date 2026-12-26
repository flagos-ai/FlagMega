# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.passes.functions import (
    propagate_function_boundary_layouts, )


class _PackedIdentity(fm.Module):

    def __init__(self):
        super().__init__(dialect="ftt", stage="plan-layout", entry="main")

    def forward(self):
        logical_type = fm.tensor_type("float32", (2, 16))
        parameter = self.input("parameter", logical_type, id="parameter")
        packed = fm.F.tensors.repack(parameter, lanes=(8, ), axes=(1, ), name="packed")
        restored = fm.F.tensors.repack(packed, axes=(1, ), name="restored")
        value = self.input("value", logical_type, id="value")
        call = fm.F.builtin.call(
            value,
            result_type=logical_type,
            callee="identity",
            name="call",
        )
        self.function("main", (value, ), (call, ))
        self.function("identity", (parameter, ), (restored, ))


def test_pack_unpack_identity_becomes_a_typed_vector_function_boundary():
    original = _PackedIdentity().build()
    rewritten = propagate_function_boundary_layouts(original)

    identity = rewritten.function_map["identity"]
    assert identity.outputs == identity.parameters
    assert isinstance(
        rewritten.node_map[identity.parameters[0]].type.dtype,
        fm.VectorType,
    )
    assert sum((node.op == "tensors.repack" and "lanes" in node.attrs) for node in rewritten.nodes) == 1
    assert sum((node.op == "tensors.repack" and "lanes" not in node.attrs and ("axis" in node.attrs or "axes" in node.attrs)) for node in rewritten.nodes) == 1

    value = torch.randn(2, 16)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(
        evaluator.run(rewritten, {"value": value})[0],
        evaluator.run(original, {"value": value})[0],
    )
