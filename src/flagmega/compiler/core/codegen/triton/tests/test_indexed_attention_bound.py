# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Bounded indexed attention trims only the invisible suffix of each index row."""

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
@pytest.mark.parametrize("target", ("ascend-910", "nvidia-sm90"))
def test_wide_index_row_selects_bounded_two_pass(tmp_path, query_dtype, index_width, use_bound, target):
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
    compiled = Compiler(CompileOptions(target=target, codegen_backend="triton")).compile(module).module
    path = write_artifact(compiled, tmp_path / "artifact", target=target, emit_executable=True)
    code = read_program_sources(path)
    if target == "ascend-910":
        assert ("ragged_paged_attention/indexed_bounded" in code) == use_bound
    else:
        assert "ragged_paged_attention/indexed" in code
        assert ("ragged_paged_attention/indexed_split_kv" in code) == use_bound
    assert ("while (scan_chunk > 0) & (kv_limit == 0):" in code) == use_bound
    if use_bound:
        assert ("tl.range(split * " if target == "nvidia-sm90" else "tl.range(0, kv_limit,") in code
        assert ", kv_limit," in code


@pytest.mark.parametrize(("platform", "architecture", "variants"), (
    ("ascend", "c220", ("portable", "indexed_bounded")),
    ("nvidia", "sm90", ("indexed", "indexed")),
))
def test_trims_after_actual_last_visible_index(tmp_path, platform, architecture, variants):
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    registry = TritonTemplateRegistry()
    common = dict(
        family="ragged_paged_attention", signature="q, cache, indices, slots, pages, output", query="q",
        cache="cache", indices="indices", slots="slots", pages="pages", output="output",
        query_offset="head * 32 + dim", output_offset="head * 32 + dim", index_offset="begin + row",
        index_width=2051, width=32, tile_d=32, tile_kv=32, storage_rows=16, block=16,
        page_width=2, sequences=1, heads=1, query_heads=2, layer=0, layers=1,
        online=False, is_ragged_state=False, quantized_cache=False, scale=0.125, query_dtype="tl.float32",
    )
    source = [dedent("""
        import torch
        import triton
        import triton.language as tl
        from triton.runtime import interpreter

        original_patch_lang_tensor = interpreter._patch_lang_tensor

        def patch_lang_tensor(tensor, *args, **kwargs):
            original_patch_lang_tensor(tensor, *args, **kwargs)
            # NumPy 2.4 requires explicit extraction from the interpreter's one-element arrays.
            tensor.__index__ = lambda value: int(value.handle.data.item())

        interpreter._patch_lang_tensor = patch_lang_tensor
    """)]
    if platform == "nvidia":
        pytest.importorskip("triton.experimental.tle.language")
        source.append("import triton.experimental.tle.language as tle\ntle.gpu.set_layout = lambda value, layout: value\n")
    for variant, name in zip(variants, ("reference", "bounded"), strict=True):
        call = {**common, "variant": variant, "symbol": f"attend_{name}"}
        if name == "bounded":
            call.update(index_scan_tile=256, index_scan_offset="scan_position")
        rendered = registry.render_kernel(
            KernelTemplateSpec("ragged_paged_attention", variant, platform, architecture),
            {"render_calls": [call], "distributed_entry": False, "dynamic_execution": True, "num_warps": 4,
             "mesh_hierarchy": (1,)},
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
            attend_reference[(2,)](q, cache, indices, slots, pages, baseline)
            attend_bounded[(2,)](q, cache, indices, slots, pages, bounded)
            torch.testing.assert_close(bounded, baseline, rtol=0, atol=0)
    """))
    path = tmp_path / "indexed_attention.py"
    path.write_text("\n".join(source))
    completed = subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
