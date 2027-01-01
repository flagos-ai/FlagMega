# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check SM90 Hyper-Connection stream collapse lowering."""

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.ir import F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


class _StreamCollapse(Module):
    def forward(self):
        norm = self.input("norm", tensor_type("float32", (1, 4, 2048)))
        gate = self.input("gate", tensor_type("float32", (1, 8192)))
        scores = F.tensors.reshape(F.math.sigmoid(gate), (1, 4, 2048))
        weighted = F.math.mul(norm, scores)
        result = F.math.scale(F.math.reduce_sum(weighted, axes=(1,), keep_dims=False), scale=0.25)
        self.function("main", (norm, gate), (result,))


def test_sm90_single_owner_collapse_lowering_uses_tiled_region(tmp_path):
    module = _StreamCollapse(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    selected = [selection.candidate_id for selection in compiled.module.selections if selection.point_id.startswith("tir.")]
    assert selected == ["tir.hc_stream_collapse.tiled"]
    package = render_triton_package(compiled.module, tmp_path / "generated")
    kernel, = package["kernels"]
    assert kernel["grid"] == [8, 1, 1]
    assert kernel["program_kind"] == "ordinary"
    assert not kernel["requires_grid_wide_sync"]


@pytest.mark.gpu
@pytest.mark.nvidia
def test_sm90_tiled_stream_collapse_matches_eager(tmp_path):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")

    module = _StreamCollapse(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    artifact = write_artifact(
        compiled.module, tmp_path / "hc-collapsed", target="nvidia-sm90", emit_executable=True,
    )
    verify_artifact(artifact)
    generator = torch.Generator(device="cuda").manual_seed(11)
    norm = torch.randn((1, 4, 2048), generator=generator, device="cuda")
    gate = torch.randn((1, 8192), generator=generator, device="cuda")
    expected = (norm * gate.sigmoid().reshape_as(norm)).sum(dim=1) * 0.25
    actual = torch.empty_like(expected)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(norm, gate, output=actual)
        runtime.run_into(actual, norm, gate)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
