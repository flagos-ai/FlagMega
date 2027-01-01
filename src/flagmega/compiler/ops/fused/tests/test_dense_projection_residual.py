# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import Compiler, ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.ops.fused import form_structured_fused_regions
from flagmega.compiler.ops.fused.dense.fuse_dense_residual import preserve_dense_projection_residuals
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh

_KIND = "dense_projection_residual"


def _graph(*, rows=1, dtype="bfloat16", expose_projection=False, residual_first=True, readonly_weight=False):
    class Graph(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type(dtype, (rows, 128)))
            weight_type = ir.tensor_type(dtype, (64, 128))
            weight = (
                ir.F.builtin.splat_const(weight_type, 0.25, name="weight")
                if readonly_weight else self.input("weight", weight_type)
            )
            residual = self.input("residual", ir.tensor_type(dtype, (rows, 64)))
            projection = ir.F.math.matmul(source, weight, transpose_b=True, name="projection")
            operands = (residual, projection) if residual_first else (projection, residual)
            result = ir.F.math.add(*operands, name="result")
            inputs = (source, residual) if readonly_weight else (source, weight, residual)
            self.function("main", inputs, (result, projection) if expose_projection else (result,))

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


@pytest.mark.parametrize("readonly_weight", (False, True))
def test_sm90_projection_residual_pdl_prefetches_only_readonly_weights(readonly_weight, tmp_path):
    graph = preserve_dense_projection_residuals(_graph(readonly_weight=readonly_weight))
    compiled = Compiler().compile(graph).module

    class LiteralWeights:
        def load_tensor(self, name, *, device="cpu"):
            raise AssertionError(f"Unexpected checkpoint tensor {name}")

    artifact = write_artifact(
        compiled, tmp_path / "artifact", target="nvidia-sm90", checkpoint=LiteralWeights(), emit_executable=True,
    )
    manifest, _ = load_artifact(artifact)
    kernel, = [entry for entry in manifest["codegen"]["kernels"] if "result" in entry["calls"]]
    assert kernel["launch_pdl"]
    program = artifact / "program_sources" / f"{kernel['entry_symbol']}.py"
    source = program.read_text()
    assert source.count("griddepcontrol.wait;") == 1
    assert source.count("griddepcontrol.launch_dependents;") == 1
    assert ("tl.range(1, " in source) is readonly_weight
    if readonly_weight:
        assert source.index("_fm_w = tl.load") < source.index("griddepcontrol.wait;")
        assert source.index("griddepcontrol.wait;") < source.index("_fm_x = tl.load")


@pytest.mark.parametrize("readonly", (False, True))
def test_dependent_residual_projection_preloads_only_readonly_weight(readonly, tmp_path):
    class Graph(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("bfloat16", (1, 6144)))
            residual = self.input("residual", ir.tensor_type("bfloat16", (1, 256)))
            wtype = ir.tensor_type("bfloat16", (256, 6144))
            weight = ir.F.builtin.splat_const(wtype, 0.125) if readonly else self.input("weight", wtype)
            projection = ir.F.math.matmul(source, weight, transpose_b=True, name="projection")
            result = ir.F.math.add(projection, residual, name="result")
            args = (source, residual) if readonly else (source, residual, weight)
            self.function("main", args, (result,))

    graph = Graph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"single_gpu_ordinary_decode": True, "nvidia_pdl": True, "prefer_static_pdl": True},
    ).build()
    graph = replace(graph, nodes=tuple(
        with_execution_mesh(replace(node, metadata={"kernel_program_kind": "ordinary"}), ExecutionMesh.dynamic())
        if node.id == "projection" else node
        for node in graph.nodes
    ))
    compiled = Compiler().compile(preserve_dense_projection_residuals(graph)).module
    path = write_artifact(compiled, tmp_path / "artifact", target="nvidia-sm90", emit_source=True)
    sources = (path / "program_sources").glob("*.py")
    assert any("_dense_residual_pdl(" in file.read_text() for file in sources) == readonly
