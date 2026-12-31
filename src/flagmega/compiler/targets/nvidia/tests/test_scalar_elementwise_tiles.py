# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scalar element types do not imply serial single-lane tensor execution."""

from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
import pytest

from flagmega import ir as fm
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler import Compiler
from flagmega.compiler.core.codegen.triton.families.selection.loader import portable_triton_implementation_model
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.compiler.targets.nvidia.sm90.target import NvidiaSm90Target


@pytest.mark.parametrize("variant", ("add", "mul", "silu", "cast"))
def test_scalar_elementwise_catalog_schedules_a_tensor_tile(variant):
    implementation = next(value for value in portable_triton_implementation_model().implementations
                          if value.id == f"tir.elementwise.{variant}.scalar")
    assert implementation.contract["vectorization_kind"] == "scalar"
    assert implementation.parameters["elements_per_program"] == 256


def test_unpacked_cast_keeps_scalar_ir_but_emits_parallel_tile(tmp_path):

    class Graph(fm.Module):

        def forward(self):
            value = self.input("value", fm.tensor_type("bfloat16", (4096, )), id="value")
            result = fm.F.tensors.cast(value, fm.DType.FLOAT32, name="cast")
            self.function("main", (value, ), (result, ))

    module = Graph(dialect="nn", stage="distribute", entry="main").build()
    lowered = Compiler().compile(module).module
    package = render_triton_package(lowered, tmp_path / "generated")
    call = next(value for value in package["runtime_binding"]["call_abi"]["kernel_calls"]
                if value["semantic_op"] == "tensors.cast")
    schedule = call["parameters"]["vector_schedule"]
    assert schedule["contract"]["kind"] == "scalar"
    assert schedule["physical"]["elements_per_program"] == 256
    source = read_program_sources(tmp_path / "generated")
    assert "tl.range(0, 4096, 256)" in source
    assert "tl.range(0, 4096, 1)" not in source


@pytest.mark.parametrize(
    ("width", "iq4_experts", "keep_scalar"),
    [(64, True, False), (512, True, True), (512, False, False)],
)
def test_sm90_only_avoids_large_tensor_repacks_for_iq4_expert_decode(width, iq4_experts, keep_scalar):
    class Graph(fm.Module):
        def forward(self):
            value = self.input("value", fm.tensor_type("float32", (1, 256)))
            weight = self.input("weight", fm.tensor_type("float32", (width, 256)))
            residual = self.input("residual", fm.tensor_type("float32", (1, width)))
            projection = fm.F.math.matmul(value, weight, transpose_b=True)
            result = fm.F.math.add(projection, residual, name="result")
            parameters, outputs = (value, weight, residual), (result,)
            if iq4_experts:
                bank = self.input("bank", fm.tensor_type("uint8", (2, 32, 136)))
                route = self.input("route", fm.tensor_type("int32", (1, 1)))
                expert_weight = encoded_weight(bank, dtype=fm.DType.FLOAT32, encoding="IQ4_XS")
                outputs += (fm.F.nn.grouped_matmul(value, expert_weight, route),)
                parameters += (bank, route)
            self.function("main", parameters, outputs)

    module = Graph(dialect="high_level", stage="imported", entry="main", metadata={"scope": "text-decoder"}).build()
    assert NvidiaSm90Target().prefer_scalar_vectorization(module.node_map["result"], module) is keep_scalar
