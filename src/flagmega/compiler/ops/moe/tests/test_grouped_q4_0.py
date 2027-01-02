# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.compiler.targets import Ascend910Target
from tests.compiler_host import compiler_for_target


@pytest.mark.parametrize(
    ("topology", "tokens", "variant", "grid", "tiles_per_program"),
    [("ascend-910c-24aic", 1, "c220_q4_0_gemv", 43, 3),
     ("ascend-910b-20aic", 1, "c220_q4_0_gemv", 32, 4),
     ("ascend-910c-24aic", 2, "portable", 256, 1)],
)
def test_ascend_schedules_packed_grouped_q4_0_on_vector_cores(tmp_path, topology, tokens, variant, grid,
                                                            tiles_per_program):
    class Projection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (tokens, 2048)))
            bank = self.input("bank", ir.tensor_type("uint8", (11, 512, 1152)))
            indices = self.input("indices", ir.tensor_type("int32", (tokens, 8)))
            weights = encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding="Q4_0")
            result = ir.F.nn.grouped_matmul(source, weights, indices, name="project_experts")
            self.function("main", (source, bank, indices), (result,))

    imported = Projection(dialect="high_level", stage="imported", entry="main").build()
    target = Ascend910Target(topology=topology)
    final = compiler_for_target(target).compile(imported).module
    call, = final.metadata["codegen_package_plan"]["calls"]
    assert call["variant"] == variant
    package = render_triton_package(final, tmp_path / "codegen")
    kernel, = package["kernels"]
    assert kernel["grid"] == [grid, 1, 1]
    assert kernel["launch_recipe"]["tile_size"] == tiles_per_program
    assert not kernel["requires_grid_wide_sync"]
    if tokens == 1:
        assert kernel["num_warps"] == 1
        source = read_program_sources(tmp_path / "codegen", package)
        assert "ACCUMULATE_LANES=True" in source


def test_ascend_constant_grouped_q4_0_repacks_to_planar(tmp_path):
    class ConstGrouped(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, 2048)))
            bank = self.weight("bank", ir.tensor_type("uint8", (11, 512, 1152)), source="test.gguf", key="bank")
            indices = self.input("indices", ir.tensor_type("int32", (1, 8)))
            weights = encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding="Q4_0")
            result = ir.F.nn.grouped_matmul(source, weights, indices, name="project_experts")
            self.function("main", (source, indices), (result,))

    imported = ConstGrouped(dialect="high_level", stage="imported", entry="main").build()
    target = Ascend910Target(topology="ascend-910c-24aic")
    final = compiler_for_target(target).compile(imported).module
    assert any(
        node.op == "tensors.repack" and node.attrs.get("transform") == "q4_0_planar"
        for recipe in final.constant_recipes
        for node in recipe.nodes
    )
    package = render_triton_package(final, tmp_path / "codegen")
    source = read_program_sources(tmp_path / "codegen", package)
    assert "PLANAR=True" in source
