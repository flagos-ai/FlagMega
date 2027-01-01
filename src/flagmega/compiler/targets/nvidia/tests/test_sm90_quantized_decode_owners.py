# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Ordinary ownership across tiled GGUF projections and cache updates."""

from flagmega import ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight, scaled_projection
from flagmega.compiler.targets.nvidia.sm90.target import NvidiaSm90Target
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, with_execution_mesh
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from tests.compiler_host import compiler_for_target


def test_single_token_gguf_keeps_tiled_projection_and_local_cache_update(tmp_path):
    class Graph(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, 256)))
            weight = self.input("weight", ir.tensor_type("uint8", (512, 136)))
            bank = self.input("bank", ir.tensor_type("uint8", (2, 512, 136)))
            route = self.input("route", ir.tensor_type("int32", (1, 1)))
            config = PagedAttentionStateConfig(1, 1, 512, num_blocks=2, cache_dtype=ir.DType.FLOAT16)
            state = self.input("state", config.ref_type)
            layer = self.input("layer", ir.tensor_type("int32", ()))
            advance = self.input("advance", ir.tensor_type("bool", ()))
            projection = scaled_projection(
                value, weight, None, weight_encoding="IQ4_XS", weight_block_n=1, weight_block_k=256,
                activation_quantization="ggml_q8_1_fp32", name="projection",
            )
            bank_weight = encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding="IQ4_XS")
            branch = ir.F.nn.grouped_matmul(value, bank_weight, route, name="grouped")
            slots = ir.F.math.add(ir.F.tensors.reshape(projection, (1, 1, 512)), branch)
            updated = ir.F.nn.update_paged_attention_kv_cache(
                slots, state, layer, advance, cache_kind="key", layout=("seq", "head", "dim"), name="cache_update",
            )
            self.function("main", (value, weight, bank, route, state, layer, advance), (updated,))

    module = Graph(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "tokens_per_call": 1},
    ).build()
    target = NvidiaSm90Target()
    final = compiler_for_target(target).compile(module).module
    package = render_triton_package(final, tmp_path / "generated")
    tiled = tuple(kernel for kernel in package["kernels"] if kernel["calls"] in (["projection"], ["grouped"]))
    local, = (kernel for kernel in package["kernels"] if "cache_update" in kernel["calls"])
    assert len(tiled) == 2
    assert all(kernel["program_kind"] == "ordinary" and kernel["grid"][0] > 1 for kernel in tiled)
    assert local["program_kind"] == "ordinary" and local["grid"] == [1, 1, 1]
    assert all(not kernel["requires_grid_wide_sync"] for kernel in package["kernels"])


def test_sm90_large_single_owner_permute_partitions_ctas(tmp_path):
    class Graph(ir.Module):
        def forward(self):
            large = self.input("large", ir.tensor_type("float32", (9, 8192)))
            small = self.input("small", ir.tensor_type("float32", (9, 256)))
            large_out = ir.F.tensors.permute(large, axes=(1, 0), name="large_transpose")
            small_out = ir.F.tensors.permute(small, axes=(1, 0), name="small_transpose")
            self.function("main", (large, small), (large_out, small_out))

    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    module = with_execution_mesh(module, ExecutionMesh.fixed(1))
    final = compiler_for_target(NvidiaSm90Target()).compile(module).module
    package = render_triton_package(final, tmp_path / "generated")
    large, = (kernel for kernel in package["kernels"] if "large_transpose" in kernel["calls"])
    small, = (kernel for kernel in package["kernels"] if "small_transpose" in kernel["calls"])
    assert large["grid"] == [72, 1, 1]
    assert small["grid"] == [1, 1, 1]
    assert not large["requires_grid_wide_sync"]
