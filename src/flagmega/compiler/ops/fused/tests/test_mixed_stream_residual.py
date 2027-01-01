# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Cover scalar branch gating and outer-stream injection in one ordinary launch."""

from types import SimpleNamespace

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.residual import hyper_inject
from flagmega.ir import F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


class _MixedStreamResidual(Module):
    def forward(self):
        residual = self.input("residual", tensor_type("float32", (1, 8192)))
        first = self.input("first", tensor_type("float32", (1, 2048)))
        second = self.input("second", tensor_type("float32", (1, 2048)))
        weight = self.input("weight", tensor_type("float32", (1, 1)))
        injection = self.input("injection", tensor_type("float32", (1, 4)))
        gate = F.tensors.broadcast_to(F.math.sigmoid(weight), shape=(1, 2048))
        mixed = F.math.add(first, F.math.mul(second, gate))
        result = hyper_inject(residual, mixed, injection, SimpleNamespace(hc_count=4, hidden_size=2048))
        self.function("main", (residual, first, second, weight, injection), (result,))


def _compiled():
    module = _MixedStreamResidual(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    return Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)


def test_sm90_mixed_stream_residual_fuses_scalar_and_stream_gates(tmp_path):
    compiled = _compiled()
    kernels = [s.candidate_id for s in compiled.module.selections if s.point_id.startswith("tir.")]
    assert kernels == ["tir.mixed_stream_residual.tiled"]
    package = render_triton_package(compiled.module, tmp_path / "generated")
    kernel, = package["kernels"]
    assert kernel["grid"] == [8, 1, 1]
    assert kernel["program_kind"] == "ordinary"


@pytest.mark.gpu
@pytest.mark.nvidia
def test_sm90_mixed_stream_residual_matches_eager(tmp_path):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    artifact = write_artifact(
        _compiled().module, tmp_path / "mixed-stream-residual", target="nvidia-sm90", emit_executable=True,
    )
    verify_artifact(artifact)
    generator = torch.Generator(device="cuda").manual_seed(47)
    residual, first, second, weight, injection = (
        torch.randn(shape, generator=generator, device="cuda")
        for shape in ((1, 8192), (1, 2048), (1, 2048), (1, 1), (1, 4))
    )
    mixed = first + second * weight.sigmoid()
    expected = residual + (mixed[:, None, :] * injection[:, :, None]).reshape_as(residual)
    actual = torch.empty_like(expected)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(residual, first, second, weight, injection, output=actual)
        runtime.run_into(actual, residual, first, second, weight, injection)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
