# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Checks for the Hopper split-KV path with a caller-provided index row."""

import pytest

from flagmega import CompileOptions, Compiler, ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


def indexed_module(query_dtype, cache_dtype, index_width):
    heads, width = 16, 256
    config = PagedAttentionStateConfig(1, 2, width, block_size=64, num_blocks=64, cache_dtype=cache_dtype)

    class IndexedAttention(ir.Module):
        def forward(self):
            query = self.input("q", ir.tensor_type(query_dtype, (1, heads, width)))
            state = self.input("state", config.ref_type)
            layer = self.input("layer", ir.tensor_type(ir.DType.INT32, ()))
            indices = self.input("indices", ir.tensor_type(ir.DType.INT32, (1, index_width)))
            result = ir.F.nn.paged_attention(
                query, state, layer, indices, layout=("seq", "head", "dim"), scale=width**-0.5,
                hidden_size=heads * width, name="indexed_attention",
            )
            self.function("main", (query, state, layer, indices), (result,))

    return IndexedAttention(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(("query_dtype", "cache_dtype", "index_width", "split"), [
    (ir.DType.FLOAT32, ir.DType.FLOAT16, 515, True),
    (ir.DType.FLOAT32, ir.DType.FLOAT16, 128, False),
    (ir.DType.BFLOAT16, ir.DType.FLOAT16, 515, False),
])
def test_sm90_fp32_indexed_attention_splits_kv(tmp_path, query_dtype, cache_dtype, index_width, split):
    mod = indexed_module(query_dtype, cache_dtype, index_width)
    result = Compiler(CompileOptions(target="nvidia-sm90")).compile(mod).module
    kernels = render_triton_package(result, tmp_path / "codegen")["kernels"]
    phases = [kernel for kernel in kernels if "indexed_attention" in kernel["calls"]]
    candidates = {selection.candidate_id for selection in result.selections}
    assert ("tir.ragged_paged_attention.indexed_split_kv" in candidates) == split
    if split:
        assert len(phases) == 2
        assert [kernel["grid"] for kernel in phases] == [[16, 8, 1], [16, 4, 1]]
        assert all(kernel["program_kind"] == "ordinary" and "launch_recipe" not in kernel for kernel in phases)
    else:
        assert len(phases) == 1


def test_ascend_c220_fp32_indexed_attention_splits_kv(tmp_path):
    mod = indexed_module(ir.DType.FLOAT32, ir.DType.FLOAT16, 515)
    result = Compiler(CompileOptions(target="ascend-910", topology="ascend-910c-24aic")).compile(mod).module
    kernels = render_triton_package(result, tmp_path / "codegen")["kernels"]
    phases = [kernel for kernel in kernels if "indexed_attention" in kernel["calls"]]
    candidates = {selection.candidate_id for selection in result.selections}
    assert "tir.ragged_paged_attention.c220_indexed_split_kv" in candidates
    assert [kernel["grid"] for kernel in phases] == [[48, 1, 1], [32, 1, 1]]
