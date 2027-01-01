# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Test sharing a packed SwiGLU activation under its explicit Q8 contract."""

import pytest

from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.ir import DType, F, Module, tensor_type
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def _compile(width, up_activation):
    class SwiGLU(Module):
        def forward(self):
            source = self.input("source", tensor_type("float32", (1, 2048)))
            storages = tuple(self.input(name, tensor_type("uint8", (width, 1088))) for name in ("gate", "up"))
            gate, up = [
                F.math.matmul(
                    source, encoded_weight(weight, dtype=DType.FLOAT32, encoding="IQ4_XS"),
                    transpose_b=True, activation_quantization=mode,
                )
                for weight, mode in zip(storages, ("ggml_q8_1_fp32", up_activation), strict=True)
            ]
            self.function("main", (source, *storages), (F.math.mul(F.math.silu(gate), up),))

    module = SwiGLU(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    return Compiler(CompileOptions(target="nvidia-sm90", codegen_backend="triton")).compile(module).module


@pytest.mark.parametrize(
    ("width", "up_activation", "fuses"),
    [(384, "ggml_q8_1_fp32", True), (512, "ggml_q8_1_fp32", True),
     (385, "ggml_q8_1_fp32", False), (384, "none", False)],
)
def test_sm90_packed_swiglu_selection(width, up_activation, fuses, tmp_path):
    module = _compile(width, up_activation)
    selections = [selection.candidate_id for selection in module.selections]
    assert ("tir.iq4_xs_swiglu.dp4a" in selections) is fuses
    if fuses:
        package = render_triton_package(module, tmp_path / "generated")
        kernel, = package["kernels"]
        assert kernel["grid"] == [width // 8, 1, 1]
        assert kernel["num_warps"] == 8


@pytest.mark.gpu
@pytest.mark.nvidia
@pytest.mark.parametrize("weight_scale", [2.0**-17, 2.0**-6])
def test_sm90_packed_swiglu_matches_separate_projections(tmp_path, weight_scale):
    from flagmega.artifacts import verify_artifact, write_artifact
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize
    from flagmega.ir.formats.quantized import decode_native_rows
    from flagmega.runtime import load
    from tests.devices import is_nvidia_sm90

    torch = pytest.importorskip("torch")
    if not is_nvidia_sm90():
        pytest.skip("SM90 CUDA is required")
    width = 384
    module = _compile(width, "ggml_q8_1_fp32")
    artifact = write_artifact(module, tmp_path / "swiglu", target="nvidia-sm90", emit_executable=True)
    verify_artifact(artifact)
    generator = torch.Generator(device="cuda").manual_seed(304)
    source = torch.randn((1, 2048), generator=generator, device="cuda")
    packed = torch.randint(0, 256, (2, width, 8, 136), generator=generator, device="cuda", dtype=torch.uint8)
    scale_bytes = torch.full((1,), weight_scale, device="cuda", dtype=torch.float16).view(torch.uint8)
    packed[..., :2] = scale_bytes
    gate, up = packed.reshape(2, width, 1088).unbind()
    activation = ggml_q8_1_dequantize(source, fp32=True).double()
    decoded_gate, decoded_up = (decode_native_rows(weight, "IQ4_XS", logical_k=2048).double() for weight in (gate, up))
    gate_proj = activation @ decoded_gate.T
    up_proj = activation @ decoded_up.T
    activated = torch.nn.functional.silu(gate_proj)
    expected = activated * up_proj
    output = torch.empty_like(expected, dtype=torch.float32)
    with load(artifact, device="cuda:0", trust_verified=True) as runtime:
        runtime.prepare(source, gate, up, output=output)
        runtime.run_into(output, source, gate, up)
        torch.cuda.synchronize()
    # Bound rounding in each dot product and propagate it through the SiLU
    # product. A nearly cancelled accumulator can have large relative error.
    eps = torch.finfo(torch.float32).eps
    gate_error = 8 * eps * (activation.abs() @ decoded_gate.abs().T)
    up_error = 8 * eps * (activation.abs() @ decoded_up.abs().T)
    bound = 2 * gate_error * (up_proj.abs() + up_error) + activated.abs() * up_error
    assert bool(((output - expected).abs() <= bound + 1e-5).all())
    if weight_scale == 2.0**-17:
        torch.testing.assert_close(output.double(), expected, rtol=1e-5, atol=1e-5)
