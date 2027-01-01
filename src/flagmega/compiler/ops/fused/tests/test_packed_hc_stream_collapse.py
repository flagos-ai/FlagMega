# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the typed IQ4_XS projection and stream-collapse boundary."""

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.ir import DType, F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


class _PackedStreamCollapse(Module):
    def forward(self):
        norm = self.input("norm", tensor_type("float32", (1, 4, 2048)))
        head = self.input("head", tensor_type("float32", (1, 256)))
        weight_storage = self.input("weight", tensor_type("uint8", (8192, 136)))
        weight = encoded_weight(weight_storage, dtype=DType.FLOAT32, encoding="IQ4_XS")
        gate = F.math.matmul(head, weight, transpose_b=True, activation_quantization="ggml_q8_1_fp32")
        scores = F.tensors.reshape(F.math.sigmoid(gate), (1, 4, 2048))
        result = F.math.scale(F.math.reduce_sum(F.math.mul(norm, scores), axes=(1,), keep_dims=False), scale=0.25)
        self.function("main", (norm, head, weight_storage), (result,))


def test_sm90_packed_up_projection_and_collapse_share_one_launch(tmp_path):
    module = _PackedStreamCollapse(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    kernels = [s.candidate_id for s in compiled.module.selections if s.point_id.startswith("tir.")]
    assert kernels == ["tir.packed_hc_stream_collapse.iq4_xs"]
    package = render_triton_package(compiled.module, tmp_path / "generated")
    kernel, = package["kernels"]
    assert kernel["grid"] == [512, 1, 1]
    assert kernel["num_warps"] == 8


@pytest.mark.gpu
@pytest.mark.nvidia
def test_sm90_packed_up_collapse_matches_separate_projection(tmp_path):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm90.iq4_xs_prepared import (
        iq4_xs_prepared,
    )
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    module = _PackedStreamCollapse(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    artifact = write_artifact(compiled.module, tmp_path / "packed-up", target="nvidia-sm90", emit_executable=True)
    verify_artifact(artifact)

    generator = torch.Generator(device="cuda").manual_seed(29)
    norm = torch.randn((1, 4, 2048), generator=generator, device="cuda")
    head = torch.randn((1, 256), generator=generator, device="cuda") * 0.01
    storage = torch.randint(0, 256, (8192, 136), generator=generator, device="cuda", dtype=torch.uint8)
    storage[:, 0] = 0
    storage[:, 1] = 36
    codes = torch.empty_like(head)
    scores = torch.empty((1, 8192), device="cuda")
    iq4_xs_prepared[(2,)](head, storage, scores, codes, 8192, 256, 16, 136, "prepare", True)
    iq4_xs_prepared[(512,)](head, storage, scores, codes, 8192, 256, 16, 136, "gemv", True)
    expected = (norm * scores.sigmoid().reshape_as(norm)).sum(dim=1) * 0.25
    actual = torch.empty_like(expected)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(norm, head, storage, output=actual)
        runtime.run_into(actual, norm, head, storage)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
