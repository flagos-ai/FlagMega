# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import Compiler, ir
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.ops.fused import form_structured_fused_regions
from flagmega.compiler.ops.fused.dense.fuse_dense_residual import preserve_dense_projection_residuals
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

_KIND = "dense_projection_residual"


def _graph(*, rows=1, dtype="bfloat16", expose_projection=False, residual_first=True):
    class Graph(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type(dtype, (rows, 128)))
            weight = self.input("weight", ir.tensor_type(dtype, (64, 128)))
            residual = self.input("residual", ir.tensor_type(dtype, (rows, 64)))
            projection = ir.F.math.matmul(source, weight, transpose_b=True, name="projection")
            operands = (residual, projection) if residual_first else (projection, residual)
            result = ir.F.math.add(*operands, name="result")
            self.function("main", (source, weight, residual), (result, projection) if expose_projection else (result,))

    module = Graph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"single_gpu_ordinary_decode": True, "nvidia_pdl": True},
    ).build()
    return replace(module, nodes=tuple(
        with_execution_mesh(replace(node, metadata={"kernel_program_kind": "ordinary"}), ExecutionMesh.dynamic())
        if node.id == "projection" else node
        for node in module.nodes
    ))


@pytest.mark.parametrize("residual_first", (False, True))
def test_dense_projection_residual_keeps_rounded_projection(residual_first):
    torch = pytest.importorskip("torch")
    source = _graph(residual_first=residual_first)
    prepared = preserve_dense_projection_residuals(source)
    fused = form_structured_fused_regions(prepared, supported_kinds={_KIND})
    region = fused.node_map["result"]
    assert region.op == "builtin.fused_region"
    assert region.attrs["schedule_hint"]["residual_first"] is residual_first
    assert tuple(node.op for node in region.attrs["region"].nodes[-2:]) == ("math.matmul", "math.add")

    rng = torch.Generator().manual_seed(428)
    activation = torch.randn(1, 128, generator=rng).bfloat16()
    weight = torch.randn(64, 128, generator=rng).bfloat16()
    full_projection = activation.float() @ weight.float().T
    residual = -full_projection.bfloat16()
    feeds = {"source": activation, "weight": weight, "residual": residual}
    evaluator = TorchEvaluator(DictWeightResolver({}))
    expected, = evaluator.run(source, feeds)
    actual, = evaluator.run(fused, feeds)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.count_nonzero(expected) == 0
    assert torch.count_nonzero((full_projection + residual.float()).bfloat16()) > 0

    selected = Compiler().compile(prepared, stop_after="fuse-regions").module
    assert "tir.dense_matmul_residual.sm90_split_n_gemv" in {item.candidate_id for item in selected.selections}


@pytest.mark.parametrize("kwargs", ({"rows": 2}, {"dtype": "float32"}, {"expose_projection": True}))
def test_dense_projection_residual_rejects_incompatible_projections(kwargs):
    graph = _graph(**kwargs)
    assert preserve_dense_projection_residuals(graph) is graph


def test_dense_projection_residual_preserves_explicit_residual_mesh():
    graph = _graph()
    pinned = ExecutionMesh.fixed((2,), axes=("b",))
    graph = replace(graph, nodes=tuple(
        with_execution_mesh(node, pinned) if node.id == "result" else node
        for node in graph.nodes
    ))
    assert preserve_dense_projection_residuals(graph) is graph
