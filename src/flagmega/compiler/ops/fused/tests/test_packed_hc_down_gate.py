# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Verify the fused head and injection epilogues of a packed IQ4_XS projection."""

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.ir import DType, F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


class _PackedDownGate(Module):
    def forward(self):
        source = self.input("source", tensor_type("float32", (1, 8192)))
        storage = self.input("weight", tensor_type("uint8", (260, 4352)))
        weight = encoded_weight(storage, dtype=DType.FLOAT32, encoding="IQ4_XS")
        raw = F.math.matmul(source, weight, transpose_b=True, activation_quantization="ggml_q8_1_fp32")
        head = F.tensors.slice(raw, starts=(0,), ends=(256,), axes=(1,))
        head = F.math.silu(F.math.scale(head, scale=0.25))
        gate = F.tensors.slice(raw, starts=(256,), ends=(260,), axes=(1,))
        gate = F.math.scale(F.math.sigmoid(F.math.scale(gate, scale=0.25)), scale=2.0)
        consumed_head = F.tensors.reshape(head, (1, 4, 64))
        self.function("main", (source, storage), (consumed_head, gate))


def test_sm90_packed_down_projection_fuses_both_epilogues(tmp_path):
    module = _PackedDownGate(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    kernels = [s.candidate_id for s in compiled.module.selections if s.point_id.startswith("tir.")]
    assert kernels == ["tir.packed_hc_down_gate.iq4_xs"]
    package = render_triton_package(compiled.module, tmp_path / "generated")
    kernel, = package["kernels"]
    assert kernel["grid"] == [260, 1, 1]
    assert kernel["num_warps"] == 4


@pytest.mark.gpu
@pytest.mark.nvidia
def test_sm90_packed_down_gate_matches_separate_projection(tmp_path):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.compiler.ops.matmul.codegen.triton.kernels.platforms.nvidia.sm90.iq4_xs_prepared import (
        iq4_xs_prepared,
    )
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    module = _PackedDownGate(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    compiled = Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module)
    artifact = write_artifact(compiled.module, tmp_path / "packed-down", target="nvidia-sm90", emit_executable=True)
    verify_artifact(artifact)

    generator = torch.Generator(device="cuda").manual_seed(31)
    source = torch.randn((1, 8192), generator=generator, device="cuda") * 0.01
    storage = torch.randint(0, 256, (260, 32, 136), generator=generator, device="cuda", dtype=torch.uint8)
    storage[..., 0] = 0
    storage[..., 1] = 36
    storage = storage.reshape(260, 4352)
    codes = torch.empty_like(source)
    raw = torch.empty((1, 260), device="cuda")
    iq4_xs_prepared[(64,)](source, storage, raw, codes, 260, 8192, 1, 4352, "prepare", True)
    iq4_xs_prepared[(260,)](source, storage, raw, codes, 260, 8192, 1, 4352, "gemv", True)
    expected_head = torch.nn.functional.silu(raw[:, :256] * 0.25).reshape(1, 4, 64)
    expected_gate = (raw[:, 256:] * 0.25).sigmoid() * 2.0
    actual_head, actual_gate = torch.empty_like(expected_head), torch.empty_like(expected_gate)
    args = (source, storage, actual_head, actual_gate)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(*args)
        runtime.run_into(*args)
        torch.cuda.synchronize()
    torch.testing.assert_close(actual_head, expected_head, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(actual_gate, expected_gate, rtol=1e-5, atol=1e-5)
