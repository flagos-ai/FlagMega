# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Exercise the typed IQ4_XS projection and stream-collapse boundary."""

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
