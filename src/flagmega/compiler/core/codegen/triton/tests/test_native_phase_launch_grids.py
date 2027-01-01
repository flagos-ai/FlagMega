# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler import Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.options import CompileOptions
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


@pytest.mark.parametrize(
    ("target", "encoding", "mode", "n", "k", "row_bytes", "effective_grids"),
    [
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 32, 2048, 1088, ((32, 1, 1),)),
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 260, 8192, 4352, ((65, 1, 1),)),
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 512, 2048, 1088, ((16, 1, 1), (256, 1, 1))),
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 2048, 4096, 2176, ((128, 1, 1),)),
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 8192, 2048, 1088, ((256, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 8192, 2048, 1408, ((256, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 12288, 2048, 1408, ((384, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 16384, 2048, 1408, ((512, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 260, 8192, 5632, ((65, 1, 1),)),
        ("nvidia-sm90", "iq4_xs", "ggml_q8_1_fp32", 1536, 512, 272, ((192, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 512, 2048, 1408, ((128, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 513, 2048, 1408, ((33, 1, 1),)),
        ("nvidia-sm90", "q5_k", "ggml_q8_1_ds4", 320, 8192, 5632, ((80, 1, 1),)),
        ("nvidia-sm90", "q6_k", "ggml_q8_1", 1025, 512, 420, ((4, 1, 1), (65, 1, 1))),
        ("ascend-910", "q4_0", "dynamic_fp8", 4096, 512, 288, ((16, 1, 1), (48, 1, 1))),
        ("ascend-910", "q4_0", "ggml_q8_1_fp32", 32, 2048, 1152, ((48, 1, 1), (32, 1, 1))),
    ],
)
def test_projection_launches_keep_their_physical_grids(
    tmp_path, target, encoding, mode, n, k, row_bytes, effective_grids,
):
    class Projection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, k)))
            packed = self.input("weights", ir.tensor_type("uint8", (n, row_bytes)))
            weight = ir.F.tensors.quantize(
                packed, encoding=encoding, native_encoding=encoding.upper(),
                logical_dtype="float32", logical_width=k,
            )
            projected = ir.F.math.matmul(source, weight, transpose_b=True, activation_quantization=mode)
            self.function("main", (source, packed), (projected,))

    imported = Projection(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target=target, codegen_backend="triton")).compile(imported).module
    phases = render_triton_package(compiled, tmp_path / "codegen")["kernels"]
    assert len(phases) == len(effective_grids)
    if target == "nvidia-sm90" and encoding == "q5_k" and n >= 8192:
        assert phases[0]["num_warps"] == 16
    suffixes = [phase.get("entry_symbol", phase["symbol"]).rsplit("_", 1)[-1] for phase in phases]
    if len(effective_grids) == 2:
        assert suffixes == ["prepare", "gemv"]
    else:
        assert suffixes[0] not in {"prepare", "gemv"}
    assert tuple(tuple(phase["grid"]) for phase in phases) == effective_grids
    # Static recipes take precedence over the recorded grid during runtime preparation.
    runtime_grids = tuple(
        (TaskLaunchRecipe.from_data(phase["launch_recipe"]).resolve(sm_count=132)
         if "launch_recipe" in phase else tuple(phase["grid"]))
        for phase in phases
    )
    assert runtime_grids == effective_grids
