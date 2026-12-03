# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FP8 MMA variants are offered only on platforms with a template for them."""

import pytest

from flagmega.targets import get_target


@pytest.mark.parametrize("target,keeps_mma", [("nvidia-sm90", True), ("nvidia-sm120", False),
                                              ("amd-gfx1201", False), ("amd-gfx1100", False)])
def test_fp8_mma_is_offered_only_where_a_template_renders_it(target, keeps_mma):
    model = get_target(target).triton_implementation_model
    ids = {implementation.id for implementation in model.implementations}
    for family in ("block_fp8", "matmul_glu"):
        assert (f"tir.{family}.mma" in ids) is keeps_mma
        assert f"tir.{family}.mma" not in model.preferences[family] or keeps_mma
        assert f"tir.{family}.simt" in ids


@pytest.mark.parametrize("target", ["nvidia-sm90", "nvidia-sm120", "amd-gfx1201"])
def test_an_fp8_projection_renders_on_every_fp8_target(tmp_path, target):
    from math import ceil

    from flagmega import ir as fm
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import Compiler
    from flagmega.options import CompileOptions

    n, k = 256, 1024

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (1, k)), id="value")
            weight = self.input("weight", fm.tensor_type("float8_e4m3fn", (n, k)), id="weight")
            scale = self.input("weight_scale", fm.tensor_type("float32", (ceil(n / 128), ceil(k / 128))),
                               id="weight_scale")
            output = fm.F.math.block_scaled_matmul(value, weight, scale, weight_block_n=128, weight_block_k=128,
                                                   name="projection")
            self.function("main", (value, weight, scale), (output, ))

    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    lowered = Compiler(CompileOptions(target=target)).compile(module).module
    path = write_artifact(lowered, tmp_path / "artifact", target=target, emit_executable=True)
    assert "# flagmega-kernel: block_fp8/" in (path / "generated_kernels.py").read_text()
