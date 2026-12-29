# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Feature regression: INT8 quantized KV cache rendering across Triton targets."""

import ast

import pytest

from flagmega.compiler.core.codegen.triton.templates import TritonTemplateRegistry


def _int8_kv_context(platform: str) -> dict[str, object]:
    return {
        "platform": platform,
        "mesh_size": 1,
        "mesh_hierarchy": (),
        "grid_mesh": False,
        "distributed_entry": False,
        "render_calls": [
            {
                "family": "update_paged_attention_kv_cache",
                "variant": "decode_local",
                "symbol": "kv_update",
                "signature": "kv_cache, slots, block_table, seq_lens, slot_mapping, query_start_loc",
                "kv_cache": "kv_cache",
                "slots": "slots",
                "block_table": "block_table",
                "sequence_lengths": "seq_lens",
                "slot_mapping": "slot_mapping",
                "query_start_loc": "query_start_loc",
                "advance_sequence": "True",
                "metadata_writer_active": "True",
                "shared_kv": True,
                "pooled_ratio": 0,
                "kv_quant": "int8_g64",
                "head_dim": 128,
                "num_tokens": 1,
                "block_size": 16,
                "layer_id": 0,
                "num_kv_heads": 2,
                "cache_index": 0,
                "cache_strides": (4096, 2048, 1024, 256),
                "scales_row_offset": 512,
                "active_slots": 1,
                "slot_tile": 1,
                "element_capacity": 256,
                "element_tile": 256,
                "slot_stride": 256,
                "cache_kind": 0,
            }
        ],
    }


def test_nvidia_renders_ptx_int8_kv_packer():
    source = TritonTemplateRegistry().render(
        "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
        _int8_kv_context("nvidia"),
    )
    ast.parse(source)
    assert "tl.inline_asm_elementwise" in source
    assert "cvt.rni.sat.s8.f32" in source


@pytest.mark.parametrize("platform", ["amd", "ascend", "enflame", "iluvatar"])
def test_non_nvidia_targets_render_portable_int8_kv_fallback(platform):
    source = TritonTemplateRegistry().render(
        "kernels/attention/update_paged_attention_kv_cache/decode.py.jinja",
        _int8_kv_context(platform),
    )
    ast.parse(source)
    assert "tl.inline_asm_elementwise" not in source
    assert "round_up = (fraction > 0.5)" in source
