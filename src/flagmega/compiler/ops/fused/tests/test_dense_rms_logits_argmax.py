# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for SM90 fused RMSNorm + LM-head + argmax and Ascend C220 Q4_0 / tiled-rows."""

import ast

import pytest

from flagmega import ir
from flagmega.compiler import CompileOptions, Compiler
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.ops.fused.dense.fuse_rms_logits_argmax import preserve_rms_dense_logits_argmax
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh


def test_sm90_fuses_dense_rms_logits_argmax_with_persistent_zeroed_partials(tmp_path):
    class VocabHead(ir.Module):
        def forward(self):
            hidden = self.input("hidden", ir.tensor_type("bfloat16", (1, 2048)))
            norm_w = ir.F.builtin.splat_const(ir.tensor_type("bfloat16", (2048,)), 1.0, name="norm_w")
            lm_w = ir.F.builtin.splat_const(ir.tensor_type("bfloat16", (128256, 2048)), 0.01, name="lm_w")
            normed = ir.F.nn.rms_norm(hidden, norm_w, epsilon=1e-5)
            proj = ir.F.math.matmul(normed, lm_w, transpose_b=True, output_data_type="bfloat16")
            logits = ir.F.tensors.cast(proj, dtype="float32")
            next_token = ir.F.nn.greedy_sample(logits)
            self.function("main", (hidden,), (logits, next_token))

    imported = VocabHead(
        dialect="high_level",
        stage="imported",
        entry="main",
        metadata={"single_gpu_ordinary_decode": True, "nvidia_pdl": True},
    ).build()
    prepared = preserve_rms_dense_logits_argmax(imported)
    compiled = Compiler(CompileOptions(
        target="nvidia-sm90",
        topology="nvidia-h800-sxm",
        codegen_backend="triton",
    )).compile(prepared).module
    assert any(sel.candidate_id.startswith("tir.dense_rms_logits_argmax.") for sel in compiled.selections)
    package = render_triton_package(compiled, tmp_path)
    assert len(package["kernels"]) == 1
    assert package["kernels"][0]["grid"] == [764, 1, 1]
    source = read_program_sources(tmp_path, package)
    ast.parse(source)
    assert "dense_vocab_pdl" in source


@pytest.mark.parametrize(("width", "k", "grid"), [(256, 8192, 32), (2048, 512, 48), (2048, 2048, 48)])
def test_ascend_q4_prepared_projection_covers_qwen4_shapes_with_burst_loads(tmp_path, width, k, grid):
    class Projection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, k)))
            packed = self.input("weights", ir.tensor_type("uint8", (width, k // 32 * 18)))
            weight = ir.F.tensors.quantize(
                packed, encoding="q4_0", native_encoding="Q4_0", logical_dtype="float32", logical_width=k,
            )
            projected = ir.F.math.matmul(source, weight, transpose_b=True, activation_quantization="dynamic_fp8")
            self.function("main", (source, packed), (projected,))

    imported = Projection(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(imported).module
    package = render_triton_package(compiled, tmp_path)
    prepare, project = package["kernels"]
    assert prepare["grid"] == [k // 32, 1, 1]
    assert project["grid"] == [grid, 1, 1]
    proj_file = next(r["source"] for r in package["program_sources"] if r["symbol"] == project["entry_symbol"])
    proj_src = (tmp_path / proj_file).read_text()
    ast.parse(proj_src)
    assert "burst_q4_0_dot" in proj_src
    assert "tl.uint16" not in proj_src


def test_ascend_short_middle_axis_reduce_sum_uses_contiguous_tiled_rows(tmp_path):
    class ReduceStreams(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, 4, 2048)))
            output = ir.F.math.reduce_sum(value, axes=(1,), keep_dims=False)
            self.function("main", (value,), (output,))

    imported = ReduceStreams(dialect="high_level", stage="imported", entry="main").build()
    imported = with_execution_mesh(imported, ExecutionMesh.fixed((1,), axes=("b",)))
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(imported).module
    assert any(sel.candidate_id == "tir.reduce_sum.tiled_rows_short_middle_axis" for sel in compiled.selections)
    package = render_triton_package(compiled, tmp_path)
    source = read_program_sources(tmp_path, package)
    ast.parse(source)
    assert "tle.gpu" not in source
    assert "tl.sum(_fm_values, 0)" in source
    assert "tl.arange(0, 2048)" in source
    assert "_fm_offsets[:, None] * 2048 + _fm_row[None, :]" in source


@pytest.mark.parametrize(
    ("width", "k", "expected_layout", "expected_fp16", "expected_symbol", "expected_phases"),
    [
        (12288, 2048, "tiled_k_major", True, "_flagmega_inline_f16_q4_0_gemv", 3),
        (2048, 4096, "tiled_k_major", True, "_flagmega_inline_f16_q4_0_gemv", 3),
        (2048, 512, "tiled_k_major", False, "_flagmega_ascend_tiled_planar_q4_0_gemv", 1),
        (260, 8192, "matrix", False, "_flagmega_ascend_matrix_planar_q4_0_gemv", 2),
    ],
)
def test_ascend_constant_q4_0_repacks_to_planar_layouts(
    tmp_path, width, k, expected_layout, expected_fp16, expected_symbol, expected_phases,
):
    class ConstProjection(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, k)))
            packed = self.weight("w", ir.tensor_type("uint8", (width, k // 32 * 18)), source="test.gguf", key="w")
            weight = ir.F.tensors.quantize(
                packed, encoding="q4_0", native_encoding="Q4_0", logical_dtype="float32", logical_width=k,
            )
            projected = ir.F.math.matmul(source, weight, transpose_b=True, activation_quantization="dynamic_fp8")
            self.function("main", (source,), (projected,))

    imported = ConstProjection(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(imported).module
    assert any(
        node.op == "tensors.repack"
        and node.attrs.get("transform") == "q4_0_planar"
        and node.attrs.get("options", {}).get("layout") == expected_layout
        and bool(node.attrs.get("options", {}).get("fp16_codes", False)) is expected_fp16
        for recipe in compiled.constant_recipes
        for node in recipe.nodes
    )
    package = render_triton_package(compiled, tmp_path)
    assert len(package["kernels"]) == expected_phases
    source = read_program_sources(tmp_path, package)
    ast.parse(source)
    assert expected_symbol in source
    assert "tl.uint16" not in source


def test_ascend_constant_q4_0_swiglu_fuses_with_shared_fp8_prep(tmp_path):
    class SharedSwiGLU(ir.Module):
        def forward(self):
            source = self.input("source", ir.tensor_type("float32", (1, 2048)))
            g_raw = self.weight("gw", ir.tensor_type("uint8", (512, 1152)), source="test.gguf", key="gw")
            u_raw = self.weight("uw", ir.tensor_type("uint8", (512, 1152)), source="test.gguf", key="uw")
            gw = ir.F.tensors.quantize(
                g_raw, encoding="q4_0", native_encoding="Q4_0", logical_dtype="float32", logical_width=2048,
            )
            uw = ir.F.tensors.quantize(
                u_raw, encoding="q4_0", native_encoding="Q4_0", logical_dtype="float32", logical_width=2048,
            )
            gate = ir.F.math.matmul(source, gw, transpose_b=True, activation_quantization="dynamic_fp8")
            up = ir.F.math.matmul(source, uw, transpose_b=True, activation_quantization="dynamic_fp8")
            out = ir.F.math.mul(ir.F.math.silu(gate), up)
            self.function("main", (source,), (out,))

    imported = SharedSwiGLU(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(imported).module
    assert any(sel.candidate_id == "tir.q4_0_swiglu.c220_q4_0_swiglu" for sel in compiled.selections)
    package = render_triton_package(compiled, tmp_path)
    assert [k["grid"] for k in package["kernels"]] == [[32, 1, 1], [48, 1, 1], [8, 1, 1]]
    source = read_program_sources(tmp_path, package)
    ast.parse(source)
    assert "q4_0_swiglu_f16_split_k" in source
    assert "tl.uint16" not in source


@pytest.mark.parametrize("shape", [(1, 9, 8192), (1, 8192, 9)])
def test_ascend_2d_permute_uses_tiled_transpose(tmp_path, shape):
    class Permute(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", shape))
            output = ir.F.tensors.permute(value, axes=(0, 2, 1))
            self.function("main", (value,), (output,))

    imported = Permute(dialect="high_level", stage="imported", entry="main").build()
    imported = with_execution_mesh(imported, ExecutionMesh.fixed((1,), axes=("b",)))
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(imported).module
    assert any(sel.candidate_id == "tir.permute.c220_transpose_2d" for sel in compiled.selections)
    package = render_triton_package(compiled, tmp_path)
    kernel, = package["kernels"]
    assert kernel["grid"] == [48, 1, 1]
    source = read_program_sources(tmp_path, package)
    ast.parse(source)
    assert "transpose_2d_kernel" in source
