# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega import ir as fm
from tests.compiler_host import vectorized_graph
from flagmega.compiler import Compiler
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator


def test_vectorized_consumers_preserve_lanes_between_compute_nodes():

    class Graph(fm.Module):

        def __init__(self):
            super().__init__(dialect="high_level", stage="imported", entry="main")

        def forward(self):
            lhs = self.input("lhs", fm.tensor_type("bfloat16", (1, 16)), id="lhs")
            rhs = self.input("rhs", fm.tensor_type("bfloat16", (1, 16)), id="rhs")
            added = fm.F.math.add(lhs, rhs, name="added")
            output = fm.F.math.silu(added, name="output")
            self.function("main", (lhs, rhs), (output, ))

    module = Graph().build()
    vectorized = vectorized_graph(Compiler(), module)
    add = vectorized.node_map["added.vectorized.compute"]
    silu = vectorized.node_map["output.vectorized.compute"]
    assert add.op == "math.vectorized_binary"
    assert silu.op == "math.vectorized_unary"
    packed = vectorized.node_map[silu.inputs[0]]
    restored = vectorized.node_map[packed.inputs[0]]
    assert packed.op == restored.op == "tensors.repack"
    assert packed.type == add.type
    assert restored.inputs == (add.id,)
    assert vectorized.node_map["output"].inputs == (silu.id,)

    lhs = torch.randn(1, 16, dtype=torch.bfloat16)
    rhs = torch.randn(1, 16, dtype=torch.bfloat16)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(
        evaluator.run(vectorized, {"lhs": lhs, "rhs": rhs})[0],
        torch.nn.functional.silu(lhs + rhs),
    )

    lowered = Compiler().compile(module).module
    kernels = [dispatch for node in lowered.nodes
               if (dispatch := fm.kernel_dispatch_for_call(lowered, node)) is not None]
    add_kernel, = [kernel for kernel in kernels if kernel.semantic_op == "math.vectorized_binary"]
    assert add_kernel.parameters["vector_schedule"]["contract"]["lanes"] == (8,)
    unary = [kernel for kernel in kernels if kernel.semantic_op == "math.vectorized_unary"]
    if unary:
        assert len(unary) == 1
        assert unary[0].parameters["vector_schedule"]["contract"]["lanes"] == (8,)
    else:
        post, = add_kernel.semantic_attrs["post_ops"]
        assert post.nodes[-1].op == "math.vectorized_unary"
        assert fm.logical_type(post.input_type).dtype == fm.vector_type("bfloat16", (8,))
