# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from flagmega import ir
from flagmega.compiler.passes.core.target_independent import decompose_complex_ops
from flagmega.compiler.passes.graph.tensor.fuse_regions import fuse_regions


class Activation(ir.Module):

    def forward(self):
        value = self.input("value", ir.tensor_type("bfloat16", (1, 16)))
        doubled = ir.F.math.add(value, value, name="doubled")
        output = ir.F.math.silu(doubled, name="output")
        self.function("main", (value,), (output,))


def test_rewrite_graph_expands_fused_regions_with_their_typed_operands():
    original = Activation(dialect="high_level", stage="imported", entry="main").build()
    fused = fuse_regions(original)
    assert fused.node_map["output"].op == "builtin.fused_region"
    rewritten = ir.verify_module(decompose_complex_ops(fused))
    output = rewritten.node_map["output"]
    assert output.op == "math.silu" and output.type == original.node_map["output"].type
    doubled = rewritten.node_map[output.inputs[0]]
    assert doubled.op == "math.add"
    assert doubled.inputs == original.function_map["main"].parameters * 2
