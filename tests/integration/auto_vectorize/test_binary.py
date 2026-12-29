# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch

from flagmega import ir as fm
from tests.compiler_host import vectorized_graph
from flagmega.compiler import Compiler
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator


def _add_module(shape):
    builder = fm.IRBuilder(dialect="high_level", stage="imported")
    value_type = fm.tensor_type("bfloat16", shape)
    lhs = builder.var("lhs", value_type, id="lhs")
    rhs = builder.var("rhs", value_type, id="rhs")
    output = builder.call("math.add", [lhs, rhs], value_type, id="output")
    builder.function("main", [lhs, rhs], [output])
    return builder.build(entry="main")


def test_exact_binary_materializes_one_lane_typed_compute():
    module = _add_module((1, 16))
    vectorized = vectorized_graph(Compiler(), module)
    assert [node.op for node in vectorized.nodes[-2:]] == ["math.vectorized_binary", "tensors.repack"]
    compute = vectorized.node_map["output.vectorized.compute"]
    assert tuple(vectorized.node_map[arg].inputs for arg in compute.inputs) == (("lhs",), ("rhs",))
    assert all(vectorized.node_map[arg].attrs["lanes"] == (8,) for arg in compute.inputs)
    assert vectorized.node_map["output.vectorized.compute"].type.dtype == fm.vector_type("bfloat16", (8, ))

    lhs = torch.randn(1, 16, dtype=torch.bfloat16)
    rhs = torch.randn(1, 16, dtype=torch.bfloat16)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(
        evaluator.run(vectorized, {"lhs": lhs, "rhs": rhs})[0],
        evaluator.run(module, {"lhs": lhs, "rhs": rhs})[0],
    )

    lowered = Compiler().compile(module).module
    kernels = [
        fm.kernel_dispatch_for_call(lowered, node)
        for node in lowered.nodes
        if fm.kernel_dispatch_for_call(lowered, node) is not None
    ]
    # Complete canonical inputs are read through proven chip-local views.
    # The vectorized arithmetic owns lane addressing without staging copies.
    compute = [kernel for kernel in kernels if kernel.semantic_op == "math.vectorized_binary"]
    assert len(compute) == 1
    assert sum(kernel.semantic_op == "distributed.boxing" for kernel in kernels) == 0
    assert compute[0].parameters["vector_schedule"]["contract"]["lanes"] == (8, )
    assert compute[0].parameters["vector_schedule"]["physical"] == {
        "elements_per_program": 256,
    }


def test_non_divisible_binary_pads_inputs_and_trims_output():
    module = _add_module((3, 10))
    vectorized = vectorized_graph(Compiler(), module)
    ops = tuple(node.op for node in vectorized.nodes)
    assert ops.count("tensors.pad") == 2
    assert ops.count("tensors.repack") == 3
    output = vectorized.node_map["output"]
    assert output.op == "tensors.slice_to_shape"
    assert output.attrs["shape"] == (3, 10)
    assert all(node.attrs["pad_end"] == (0, 6) for node in vectorized.nodes if node.op == "tensors.pad")
    assert output.type == module.node_map['output'].type

    lhs = torch.randn(3, 10, dtype=torch.bfloat16)
    rhs = torch.randn(3, 10, dtype=torch.bfloat16)
    evaluator = TorchEvaluator(DictWeightResolver({}))
    torch.testing.assert_close(
        evaluator.run(vectorized, {"lhs": lhs, "rhs": rhs})[0],
        lhs + rhs,
    )
