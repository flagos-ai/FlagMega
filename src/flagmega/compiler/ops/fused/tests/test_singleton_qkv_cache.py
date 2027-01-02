# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hopper must only fuse the static, non-advancing QKV/cache update."""

import pytest

from flagmega import Compiler, ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.compiler.core.importer.core.ragged import RaggedBatch
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


@pytest.mark.parametrize(
    ("advance", "input_norm", "page_size"),
    [(False, "none", 64), (True, "none", 64), (False, "owned", 64), (False, "output", 64), (False, "none", 256)],
)
def test_sm90_singleton_qkv_cache_regions_keep_ref_identity(advance, input_norm, page_size, tmp_path):
    batch = RaggedBatch(1, 1)
    width, head_dim, kv_heads = 256, 64, 2
    query_heads = width // head_dim
    dtype = ir.DType.BFLOAT16
    layout = ("seq", "head", "dim")
    state_config = PagedAttentionStateConfig(
        2, kv_heads, head_dim, block_size=page_size, num_blocks=8, cache_dtype=dtype, **batch.paged_options,
    )

    class Decode(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type(dtype, (batch.tokens, width)))
            wq = self.input("wq", ir.tensor_type(dtype, (width, width)))
            wk = self.input("wk", ir.tensor_type(dtype, (kv_heads * head_dim, width)))
            wv = self.input("wv", ir.tensor_type(dtype, (kv_heads * head_dim, width)))
            table = self.input("rope", ir.tensor_type(ir.DType.FLOAT32, (batch.tokens, 2, head_dim // 2)))
            state = self.input("state", state_config.ref_type, id="state")
            layer = self.input("layer", ir.tensor_type(ir.DType.INT32, ()))
            no_advance = ir.F.builtin.scalar_const(ir.tensor_type(ir.DType.BOOL, ()), False)
            advance_value = ir.F.builtin.scalar_const(ir.tensor_type(ir.DType.BOOL, ()), advance)
            vector = ir.VectorType(dtype, (state_config.lanes,))
            inputs = (x, wq, wk, wv, table, state, layer)
            projected_input = x
            if input_norm != "none":
                norm_scale = self.input("norm_scale", ir.tensor_type(dtype, (width,)))
                inputs += (norm_scale,)
                projected_input = ir.F.nn.rms_norm(x, norm_scale, epsilon=1e-5, weight_bias=0.0)

            def project(weight, heads, rotate):
                value = ir.F.math.matmul(projected_input, weight, transpose_b=True, output_data_type=dtype)
                value = ir.F.tensors.reshape(value, (batch.tokens, heads, head_dim))
                if rotate:
                    value = ir.F.nn.rope(value, table, interleaved=False, round_products=False)
                return ir.F.tensors.repack(value, dtype=vector)

            q = project(wq, query_heads, True)
            k = project(wk, kv_heads, True)
            v = project(wv, kv_heads, False)
            keys = ir.F.nn.update_paged_attention_kv_cache(k, state, layer, no_advance, cache_kind="key", layout=layout)
            updated = ir.F.nn.update_paged_attention_kv_cache(
                v, keys, layer, advance_value, cache_kind="value", layout=layout,
            )
            attention = ir.F.nn.paged_attention(q, updated, layer, layout=layout, scale=0.125, hidden_size=width)
            attention = ir.F.tensors.repack(attention, dtype=dtype)
            logits = ir.F.tensors.cast(ir.F.tensors.reshape(attention, (batch.tokens, width)), ir.DType.FLOAT32)
            token = ir.F.nn.greedy_sample(logits)
            results = (logits, token, updated)
            if input_norm == "output":
                results += (projected_input,)
            self.function("main", inputs, results)

    source = Decode(
        dialect="high_level", stage="imported", entry="main",
        metadata={"scope": "text-decoder", "tokens_per_call": 1, "shape_bucket": batch.declaration(logits=False)},
    ).build()
    module = Compiler().compile(source).module
    ir.verify_module(module)
    artifact = write_artifact(module, tmp_path / "artifact", target="nvidia-sm90", emit_executable=True)
    manifest, _ = load_artifact(artifact)
    kernels = manifest["codegen"]["kernels"]
    qkv = [kernel for kernel in kernels if any("qkv_cache" in name for name in kernel["calls"])]
    if advance:
        assert not qkv
        return
    assert len(qkv) == 1
    assert qkv[0]["launch_pdl"] and qkv[0]["program_kind"] == "ordinary"
    assert qkv[0]["grid"] == [64, 1, 1]
    qkv_source = artifact / "program_sources" / f"{qkv[0]['entry_symbol']}.py"
    assert ("inverse_rms =" in qkv_source.read_text()) == (input_norm == "owned")
    attention_index = kernels.index(qkv[0]) + 1
    attention_kernel = kernels[attention_index]
    assert attention_kernel["launch_pdl"]
    assert attention_kernel["grid"] == [4 * query_heads, 1, 1]
    attention_source = artifact / "program_sources" / f"{attention_kernel['entry_symbol']}.py"
    source_text = attention_source.read_text()
    assert "ragged_paged_attention/portable" in source_text
    assert "griddepcontrol.wait" in source_text
    assert "if prefix <= 128:" in source_text
    assert "elif prefix <= 256:" in source_text
    assert ("elif prefix <= 384:" in source_text) == (page_size == 256)
    assert "value_dim = (task % 4) * 16" in source_text
    assert "BlockEncoding([1, 8], [4, 8]" in source_text
    state_aliases = manifest["codegen"]["runtime_binding"]["call_abi"]["result_aliases"]
    assert {item["parameter"] for item in state_aliases} == {
        f"state.{name}" for name, _ in state_config.ref_type.fields
    }
    assert all(item["parameter"] == item["result"] for item in state_aliases)
