# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify fused injection and per-stream normalization with both outputs live."""

from types import SimpleNamespace

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.residual import hyper_inject
from flagmega.ir import F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


class _InjectedRms(Module):
    def forward(self):
        residual = self.input("residual", tensor_type("float32", (1, 8192)))
        branch = self.input("branch", tensor_type("float32", (1, 2048)))
        gate = self.input("gate", tensor_type("float32", (1, 4)))
        weight = self.input("weight", tensor_type("float32", (4, 2048)))
        updated = hyper_inject(residual, branch, gate, SimpleNamespace(hc_count=4, hidden_size=2048))
        grouped = F.tensors.reshape(updated, (1, 4, 2048))
        normalized = F.nn.rms_norm(grouped, weight, epsilon=1e-6, weight_bias=1.0)
        self.function("main", (residual, branch, gate, weight), (updated, normalized))


def _compiled():
    module = _InjectedRms(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    return Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)


def test_sm90_injected_rms_uses_independent_stream_ctas(tmp_path):
    compiled = _compiled()
    chosen = [selection.candidate_id for selection in compiled.module.selections if selection.point_id.startswith("tir.")]
    assert chosen == ["tir.injected_stream_rms.tiled"]
    package = render_triton_package(compiled.module, tmp_path / "generated")
    kernel, = package["kernels"]
    assert kernel["grid"] == [4, 1, 1]
    assert kernel["program_kind"] == "ordinary"


@pytest.mark.gpu
@pytest.mark.nvidia
def test_sm90_injected_rms_eager_parity(tmp_path):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")

    artifact = write_artifact(
        _compiled().module, tmp_path / "injected-rms", target="nvidia-sm90", emit_executable=True,
    )
    verify_artifact(artifact)

    generator = torch.Generator(device="cuda").manual_seed(17)
    residual, branch, gate, weight = (
        torch.randn(shape, generator=generator, device="cuda")
        for shape in ((1, 8192), (1, 2048), (1, 4), (4, 2048))
    )
    expected_residual = residual.reshape_as(weight) + branch * gate.reshape(-1, 1)
    expected_norm = expected_residual * (expected_residual.square().mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    expected_norm = expected_norm * (weight + 1.0)
    actual_residual = torch.empty_like(residual)
    actual_norm = torch.empty_like(expected_norm).unsqueeze(0)
    arguments = (residual, branch, gate, weight, actual_residual, actual_norm)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(*arguments)
        runtime.run_into(*arguments)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual_residual, expected_residual.reshape_as(actual_residual), rtol=0, atol=0)
    torch.testing.assert_close(actual_norm, expected_norm.reshape_as(actual_norm), rtol=1e-6, atol=1e-6)
