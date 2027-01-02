# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pytest

from flagmega import Compiler, ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.ops.fused import form_structured_fused_regions
from flagmega.compiler.ops.fused.dense.fuse_dense_residual import preserve_dense_projection_residuals
from flagmega.compiler.ops.fused.dense.fuse_paired_dense_glu import preserve_paired_dense_glu_epilogues
from flagmega.compiler.targets import H800_SXM_132SM, NvidiaSm90Target
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _graph(width, *, publish_norm=False, reduction=96, readonly_projection=False, projection_width=128):
    class Graph(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type("bfloat16", (1, reduction)))
            projection_type = ir.tensor_type("bfloat16", (width, reduction))
            w = (
                ir.F.builtin.splat_const(projection_type, 0.125, name="w")
                if readonly_projection else self.input("w", projection_type)
            )
            residual = self.input("residual", ir.tensor_type("bfloat16", (1, width)))
            scale = self.input("scale", ir.tensor_type("bfloat16", (width,)))
            wg = self.input("wg", ir.tensor_type("bfloat16", (projection_width, width)))
            wu = self.input("wu", ir.tensor_type("bfloat16", (projection_width, width)))
            projection = ir.F.math.matmul(x, w, transpose_b=True, name="projection")
            added = ir.F.math.add(residual, projection, name="added")
            norm = ir.F.nn.rms_norm(added, scale, epsilon=1e-5, weight_bias=0.25, name="normalize")
            gate = ir.F.math.matmul(norm, wg, transpose_b=True, name="gate")
            up = ir.F.math.matmul(norm, wu, transpose_b=True, name="up")
            h = ir.F.math.mul(ir.F.math.silu(gate), up, name="h")
            inputs = (x, residual, scale, wg, wu) if readonly_projection else (x, w, residual, scale, wg, wu)
            self.function("main", inputs, (h, added, norm) if publish_norm else (h, added))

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


def test_hopper_vector_projection_publishes_each_original_stats_group(tmp_path):
    compiled = Compiler().compile(_prepare(_graph(2048, reduction=2048, readonly_projection=True))).module

    class LiteralWeights:
        def load_tensor(self, name, *, device="cpu"):
            raise AssertionError(f"Unexpected checkpoint tensor {name}")

    artifact = write_artifact(
        compiled, tmp_path / "artifact", target="nvidia-sm90", checkpoint=LiteralWeights(), emit_executable=True,
    )
    manifest, _ = load_artifact(artifact)
    residual, = [
        kernel for kernel in manifest["codegen"]["kernels"]
        if kernel["calls"] == ["added.projection_stats"]
    ]
    assert residual["launch_pdl"] and residual["grid"] == [256, 1, 1]
    program = artifact / "program_sources" / f"{residual['entry_symbol']}.py"
    source = program.read_text()
    weight_load = source.index("_fm_w_pre = _dense_pdl_load_weight(")
    wait = source.index("griddepcontrol.wait;", weight_load)
    assert wait < source.index("_fm_x = tl.load", weight_load)
    assert "_fm_groups = tl.reshape(_fm_sq, (2, 4))" in source
    assert "_fm_stats_slot = tl.program_id(0) * 2 + tl.arange(0, 2)" in source
    assert "tl.sum(_fm_groups, 1)" in source


@pytest.mark.parametrize(("projection_width", "expected"), ((6272, ""), (8208, "_grouped"), (8191, "")))
def test_sm90_grouped_gate_up_needs_enough_complete_output_tiles(projection_width, expected):
    prepared = _prepare(_graph(2048, projection_width=projection_width))
    from tests.compiler_host import compiler_for_target

    compiler = compiler_for_target(NvidiaSm90Target(topology=H800_SXM_132SM))
    selected = compiler.compile(prepared, stop_after="fuse-regions").module
    assert f"tir.dense_matmul_glu.sm90_split_n_gemv{expected}" in {item.candidate_id for item in selected.selections}
