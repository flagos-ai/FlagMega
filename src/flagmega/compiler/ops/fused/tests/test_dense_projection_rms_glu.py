# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import Compiler, ir
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.ops.fused import form_structured_fused_regions
from flagmega.compiler.ops.fused.dense.fuse_dense_residual import preserve_dense_projection_residuals
from flagmega.compiler.ops.fused.fuse_paired_dense_glu import preserve_paired_dense_glu_epilogues
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _graph(width, *, publish_norm=False):
    class Graph(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (1, 96)))
            w = self.input("w", ir.tensor_type("bfloat16", (width, 96)))
            residual = self.input("residual", ir.tensor_type("bfloat16", (1, width)))
            scale = self.input("scale", ir.tensor_type("bfloat16", (width,)))
            wg = self.input("wg", ir.tensor_type("bfloat16", (128, width)))
            wu = self.input("wu", ir.tensor_type("bfloat16", (128, width)))
            projection = ir.F.math.matmul(x, w, transpose_b=True, name="projection")
            added = ir.F.math.add(residual, projection, name="added")
            norm = ir.F.nn.rms_norm(added, scale, epsilon=1e-5, weight_bias=0.25, name="normalize")
            gate = ir.F.math.matmul(norm, wg, transpose_b=True, name="gate")
            up = ir.F.math.matmul(norm, wu, transpose_b=True, name="up")
            h = ir.F.math.mul(ir.F.math.silu(gate), up, name="h")
            self.function("main", (x, w, residual, scale, wg, wu), (h, added, norm) if publish_norm else (h, added))

    module = Graph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"single_gpu_ordinary_decode": True, "nvidia_pdl": True},
    ).build()
    return replace(module, nodes=tuple(
        with_execution_mesh(replace(node, metadata={"kernel_program_kind": "ordinary"}), ExecutionMesh.dynamic())
        if node.op == "math.matmul" else node
        for node in module.nodes
    ))


def _prepare(graph):
    return preserve_dense_projection_residuals(preserve_paired_dense_glu_epilogues(graph, rms_glu=True))


def test_typed_partial_stats_match_the_rounded_bf16_residual():
    torch = pytest.importorskip("torch")
    graph = _graph(128)
    prepared = _prepare(graph)
    fused = form_structured_fused_regions(prepared, supported_kinds={
        "dense_projection_residual", "paired_dense_glu", "rms_paired_dense_glu",
    })
    rms_glu = fused.node_map["h"]
    assert rms_glu.op == "builtin.fused_region"
    assert rms_glu.attrs["schedule_hint"]["with_stats"]
    assert any(node.op == "math.rsqrt" for node in rms_glu.attrs["region"].nodes)
    producer = fused.node_map[fused.node_map["added"].inputs[0]]
    assert producer.attrs["region"].region.outputs == ("added", "added.projection_stats_partials")

    rng = torch.Generator().manual_seed(127)
    shapes = {"x": (1, 96), "w": (128, 96), "residual": (1, 128), "scale": (128,),
              "wg": (128, 128), "wu": (128, 128)}
    inputs = {key: (torch.randn(shape, generator=rng) / 8).bfloat16() for key, shape in shapes.items()}
    inputs["residual"] = -(inputs["x"].float() @ inputs["w"].float().T).bfloat16() + inputs["residual"]
    evaluator = TorchEvaluator(DictWeightResolver({}))
    for actual, expected in zip(evaluator.run(fused, inputs), evaluator.run(graph, inputs), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    selected = Compiler().compile(prepared, stop_after="fuse-regions").module
    assert "tir.dense_matmul_residual.sm90_split_n_gemv" in {item.candidate_id for item in selected.selections}
    assert any(node.attrs.get("schedule_hint", {}).get("with_stats") for node in selected.nodes)


@pytest.mark.parametrize(("width", "publish_norm"), ((130, False), (128, True)))
def test_partial_stats_respect_projection_tiles_and_external_norm_users(width, publish_norm):
    prepared = _prepare(_graph(width, publish_norm=publish_norm))
    assert not prepared.node_map["added"].metadata.get("dense_projection_stats")
    fused = form_structured_fused_regions(prepared, supported_kinds={
        "dense_projection_residual", "paired_dense_glu", "rms_paired_dense_glu",
    })
    assert len(fused.node_map["h"].inputs) == (3 if publish_norm else 4)
    assert not fused.node_map["h"].attrs["schedule_hint"].get("with_stats")
