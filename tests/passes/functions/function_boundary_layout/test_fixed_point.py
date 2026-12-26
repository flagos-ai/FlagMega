# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.passes.functions import (
    function_nodes,
    propagate_function_boundary_layouts,
)


class _NestedLayoutLayer(fm.Module):

    def __init__(self):
        super().__init__(dialect="ftt", stage="plan-layout", entry="main")

    def forward(self):
        logical_type = fm.tensor_type("float32", (4, 16))
        parameter = self.input("parameter", logical_type, id="parameter")
        packed4 = fm.F.tensors.repack(parameter, lanes=(4, ), axes=(1, ), name="packed4")
        packed2 = fm.F.tensors.repack(packed4, lanes=(2, ), axes=(1, ), name="packed2")
        unpacked2 = fm.F.tensors.repack(packed2, axes=(1, ), name="unpacked2")
        result = fm.F.tensors.repack(unpacked2, axes=(1, ), name="result")

        value = self.input("value", logical_type, id="value")
        call = fm.F.builtin.call(value, result_type=logical_type, callee="layer", name="call")
        self.function("main", (value, ), (call, ))
        self.function("layer", (parameter, ), (result, ), attrs={"reusable": True})


def test_nested_pack_unpack_chain_moves_across_boundary_to_fixed_point():
    original = _NestedLayoutLayer().build()
    rewritten = propagate_function_boundary_layouts(original)

    layer = rewritten.function_map["layer"]
    parameter_type = rewritten.node_map[layer.parameters[0]].type
    assert isinstance(parameter_type.dtype, fm.VectorType)
    assert parameter_type.dtype.lanes == (2, 4)
    assert not {node.op for node in function_nodes(rewritten, layer)} & {"tensors.repack"}

    main_repack = [node for node in function_nodes(rewritten, rewritten.function_map["main"]) if node.op == "tensors.repack"]
    assert sum("lanes" in node.attrs for node in main_repack) == 2
    assert sum("lanes" not in node.attrs and ("axes" in node.attrs or "axis" in node.attrs)
               for node in main_repack) == 2

    value = torch.randn(4, 16)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(
        evaluator.run(rewritten, {"value": value})[0],
        evaluator.run(original, {"value": value})[0],
    )
