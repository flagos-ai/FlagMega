# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""The C220 indexed path trims only the invisible suffix of each index row."""

import os
import subprocess
import sys
from textwrap import dedent

import pytest

from flagmega import ir
from flagmega.artifacts import write_artifact
from flagmega.compiler import Compiler
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.options import CompileOptions
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


@pytest.mark.parametrize(("query_dtype", "index_width", "use_bound"), (
    ("float32", 2051, True), ("float32", 256, False), ("bfloat16", 2051, False),
))
def test_c220_wide_index_row_selects_bounded_two_pass(tmp_path, query_dtype, index_width, use_bound):
    class Decode(ir.Module):
        def forward(self):
            query = self.input("query", ir.tensor_type(query_dtype, (1, 4, 256)))
            state_type = PagedAttentionStateConfig(1, 2, 256, cache_dtype=ir.DType.FLOAT16).ref_type
            state = self.input("state", state_type)
            indices = self.input("indices", ir.tensor_type("int32", (1, index_width)))
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            result = ir.F.nn.paged_attention(
                query, state, layer, indices, layout=("seq", "head", "dim"), scale=0.0625, hidden_size=1024,
            )
            self.function("main", (query, state, indices), (result,))

    module = Decode(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="ascend-910", codegen_backend="triton")).compile(module).module
    path = write_artifact(compiled, tmp_path / "artifact", target="ascend-910", emit_executable=True)
    code = read_program_sources(path)
    assert ("ragged_paged_attention/indexed_bounded" in code) == use_bound
    assert ("while (scan_chunk > 0) & (kv_limit == 0):" in code) == use_bound
    assert (f"kv_limit = {index_width}" in code) != use_bound


def test_c220_trims_after_actual_last_visible_index(tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    registry = TritonTemplateRegistry()
    common = dict(
        family="ragged_paged_attention", signature="q, cache, indices, slots, pages, output", query="q",
        cache="cache", indices="indices", slots="slots", pages="pages", output="output",
        query_offset="head * 32 + dim", output_offset="head * 32 + dim", index_offset="lane",
        index_width=2051, width=32, tile_d=32, tile_kv=32, storage_rows=16, block=16,
        page_width=2, sequences=1, heads=1, query_heads=2, layer=0, layers=1,
        online=False, is_ragged_state=False, quantized_cache=False, scale=0.125, query_dtype="tl.float32",
    )
    source = ["import torch\nimport triton\nimport triton.language as tl\n"]
    for variant in ("portable", "indexed_bounded"):
        call = {**common, "variant": variant, "symbol": f"attend_{variant}"}
        if variant == "indexed_bounded":
            call.update(index_scan_tile=256, index_scan_offset="scan_position")
        rendered = registry.render_kernel(
            KernelTemplateSpec("ragged_paged_attention", variant, "ascend", "c220"), {"render_calls": [call]},
        )
        source.append(rendered.source)
    source.append(dedent("""
        generator = torch.Generator().manual_seed(409)
        q = torch.randn((1, 2, 32), generator=generator)
        cache = torch.randn((2, 1, 2, 16, 1, 32), generator=generator).half()
        slots = torch.tensor([20], dtype=torch.int32)
        pages = torch.tensor([1, 0], dtype=torch.int32)
        for last_slot in (31, 529, 2050):
            # Duplicate and unordered visible indices survive even beyond the causal prefix.
            indices = torch.full((2051,), -1, dtype=torch.int32)
            indices[3], indices[17], indices[last_slot] = 20, 4, 20
            if last_slot != 2050:
                indices[-1] = 21
            baseline, bounded = torch.empty_like(q), torch.empty_like(q)
            attend_portable[(2,)](q, cache, indices, slots, pages, baseline)
            attend_indexed_bounded[(2,)](q, cache, indices, slots, pages, bounded)
            torch.testing.assert_close(bounded, baseline, rtol=0, atol=0)
    """))
    path = tmp_path / "indexed_attention.py"
    path.write_text("\n".join(source))
    completed = subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
