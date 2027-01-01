# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.compiler.targets.nvidia.sm90.target import NvidiaSm90Target
from tests.compiler_host import compiler_for_target


@pytest.mark.parametrize(
    ("tokens", "dtype", "variant", "grid"),
    [(1, "float32", "sm90_iq4_xs_gemv", 6), (2, "float32", "portable", 6), (1, "bfloat16", "portable", 3)],
)
def test_sm90_selects_packed_iq4_xs_for_fp32_single_token_expert_projection(tmp_path, tokens, dtype, variant, grid):
    class Projection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type(dtype, (tokens, 512)))
            bank = self.input("bank", ir.tensor_type("uint8", (5, 13, 272)))
            indices = self.input("indices", ir.tensor_type("int32", (tokens, 3)))
            weights = encoded_weight(bank, dtype=ir.DType(dtype), encoding="IQ4_XS")
            result = ir.F.nn.grouped_matmul(source, weights, indices, name="project_experts")
            self.function("main", (source, bank, indices), (result,))

    imported = Projection(dialect="high_level", stage="imported", entry="main").build()
    module = compiler_for_target(NvidiaSm90Target()).compile(imported).module
    call, = module.metadata["codegen_package_plan"]["calls"]
    assert call["variant"] == variant
    package = render_triton_package(module, tmp_path / "codegen")
    kernel, = package["kernels"]
    assert kernel["grid"] == [grid, 1, 1]
    assert not kernel["requires_grid_wide_sync"]


@pytest.mark.parametrize("constant", (True, False))
def test_sm90_packed_grouped_iq4_xs_requires_proven_word_alignment(tmp_path, constant):
    class Projection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, 2048)))
            bank_type = ir.tensor_type("uint8", (11, 512, 1088))
            bank = (self.weight("bank", bank_type, source="memory", key="bank") if constant
                    else self.input("bank", bank_type))
            indices = self.input("indices", ir.tensor_type("int32", (1, 8)))
            weights = encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding="IQ4_XS")
            result = ir.F.nn.grouped_matmul(source, weights, indices, name="project_experts")
            self.function("main", (source, indices) if constant else (source, bank, indices), (result,))

    imported = Projection(dialect="high_level", stage="imported", entry="main").build()
    compiled = compiler_for_target(NvidiaSm90Target()).compile(imported).module
    package = render_triton_package(compiled, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [512, 1, 1]
    assert kernel["num_warps"] == 4
    source = read_program_sources(tmp_path, package)
    assert "grouped_matmul/sm90_iq4_xs_gemv" in source
    assert f"ALIGNED_WORDS={constant}" in source
