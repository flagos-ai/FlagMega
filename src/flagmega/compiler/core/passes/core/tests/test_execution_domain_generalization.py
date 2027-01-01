# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.importer.blocks.ffn import scaled_projection
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, node_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe
from flagmega.compiler.core.passes.core.macro_graph import prepare_distribution
from flagmega.compiler.targets import H800_SXM_132SM, RTX_5060TI_36SM, RTX_5090_170SM, NvidiaSm90Target

from tests.compiler_host import compiler_for_target


TOPOLOGIES = (RTX_5060TI_36SM, H800_SXM_132SM, RTX_5090_170SM)


def _projection(n, k, *, encoding="IQ4_XS", tokens=1, metadata=None):
    class Projection(ir.Module):
        def forward(self):
            block_bytes, quantization = {
                "IQ4_XS": (136, "ggml_q8_1_fp32"),
                "Q5_K": (176, "ggml_q8_1_ds4"),
            }[encoding]
            x = self.input("x", ir.tensor_type("float32", (tokens, k)))
            w = self.input("w", ir.tensor_type("uint8", (n, k // 256 * block_bytes)))
            y = scaled_projection(
                x, w, None, weight_encoding=encoding, weight_block_n=1, weight_block_k=256,
                activation_quantization=quantization, name="projection",
            )
            self.function("main", (x, w), (y,))

    module = Projection(dialect="high_level", stage="imported", entry="main").build()
    if metadata is None:
        return module
    from dataclasses import replace

    return replace(module, nodes=tuple(replace(node, metadata=metadata) if node.id == "projection" else node
                                       for node in module.nodes))


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("rows,width", [(4352, 2304), (640, 2304)])
@pytest.mark.parametrize("encoding", ["IQ4_XS", "Q5_K"])
def test_native_quantized_projection_covers_each_output_tile(topology, rows, width, encoding):
    module = _projection(rows, width, encoding=encoding)
    target = NvidiaSm90Target(topology=topology)
    compiler = compiler_for_target(target)
    selected = compiler.compile(module, stop_after="fuse-regions").module
    point = next(point for point in selected.selection_points if point.id == "tir.projection")
    candidate = next(item for item in point.candidates if item.id == point.default_candidate)
    params = candidate.parameters
    recipe = TaskLaunchRecipe.from_data(params["task_mapping"])
    assert params["encoding"] == encoding.lower()
    assert params["variant"] == "sm90_native_projection"
    assert recipe.program_kind.value == "ordinary"
    assert recipe.work_size * params["gemv_tile_n"] == rows
    assert recipe.tile_size == 1


def test_explicit_mesh_and_multiple_tokens_are_preserved():
    target = NvidiaSm90Target()
    pinned = ExecutionMesh.fixed((2,), axes=("b",))
    explicit = _projection(4352, 2304, metadata={"execution_mesh": pinned.to_data()})
    assert node_execution_mesh(prepare_distribution(explicit, target).node_map["projection"]) == pinned

    multi = _projection(4352, 2304, tokens=2)
    compiler = compiler_for_target(target)
    module = compiler.compile(multi, stop_after="fuse-regions").module
    point = next(point for point in module.selection_points if point.id == "tir.projection")
    candidate = next(item for item in point.candidates if item.id == point.default_candidate)
    recipe = TaskLaunchRecipe.from_data(candidate.parameters["task_mapping"])
    assert recipe.work_size * candidate.parameters["tile_n"] == 2 * 4352


@pytest.mark.parametrize(
    ("rows", "width", "variant"),
    [(32, 2048, "nvidia_dp4a"), (63, 2048, "nvidia_dp4a"), (64, 2048, "nvidia_dp4a"),
     (128, 2048, "nvidia_dp4a"), (31, 2048, "sm90_native_projection"), (129, 2048, "sm90_native_projection"),
     (64, 1792, "sm90_native_projection")],
)
def test_narrow_iq4_projection_uses_independent_dp4a_ctas(rows, width, variant):
    compiler = compiler_for_target(NvidiaSm90Target(topology=H800_SXM_132SM))
    module = compiler.compile(_projection(rows, width), stop_after="fuse-regions").module
    point = next(point for point in module.selection_points if point.id == "tir.projection")
    candidate = next(item for item in point.candidates if item.id == point.default_candidate)
    assert candidate.parameters["variant"] == variant
    if variant == "nvidia_dp4a":
        assert candidate.parameters["dp4a_tile_n"] == 1
        assert candidate.parameters["dp4a_num_warps"] == 4
        recipe = TaskLaunchRecipe.from_data(candidate.parameters["task_mapping"])
        assert recipe.work_size == rows


@pytest.mark.parametrize(("ordinary", "pdl", "scalar"), [
    (True, True, True),
    (True, False, False),
    (False, True, False),
])
def test_sm90_ordinary_pdl_keeps_residual_boundaries_scalar(ordinary, pdl, scalar):
    from flagmega.compiler.core.passes.vectorize.auto_vectorize import AutoVectorizePass

    class ResidualNorm(ir.Module):
        def forward(self):
            row = ir.tensor_type("bfloat16", (1, 1024))
            state = self.input("state", row)
            branch = self.input("branch", row)
            weight = self.input("weight", ir.tensor_type("bfloat16", (1024,)))
            residual = ir.F.math.add(state, branch, name="residual")
            norm = ir.F.nn.rms_norm(residual, weight, epsilon=1e-6, weight_bias=0.0)
            self.function("main", (state, branch, weight), (residual, norm))

    source = ResidualNorm(
        dialect="high_level", stage="imported", entry="main",
        metadata={"single_gpu_ordinary_decode": ordinary, "nvidia_pdl": pdl},
    ).build()
    selected = AutoVectorizePass.propose(source, NvidiaSm90Target(topology=H800_SXM_132SM))
    rule = selected.selection_map["vectorization.residual"].candidate_id
    assert (rule == "vectorization.scalar") is scalar
