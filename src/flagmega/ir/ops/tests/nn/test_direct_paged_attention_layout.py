# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for direct paged attention admission on fixed multi-token verify."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from flagmega.ir import DType, DimVar, Node, VectorType, tensor_type
from flagmega.ir.schemas.paged_attention_layout import direct_paged_attention_supported
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


@pytest.mark.parametrize("bounds", [(1, 16), (17, 2048), (2049, 16384)])
def test_direct_paged_attention_admits_dense_dynamic_int8_cache(bounds) -> None:
    check_paged_attention(DimVar("tokens", *bounds), cache_dtype=DType.UINT8, kv_quant="int8_g64")


def test_direct_paged_attention_admits_fixed_multi_token_verify() -> None:
    check_paged_attention(6, cache_dtype=DType.BFLOAT16)


def check_paged_attention(tokens, *, cache_dtype, kv_quant=None):
    cache = PagedAttentionStateConfig(
        num_layers=16,
        num_kv_heads=4,
        head_dim=256,
        block_size=256,
        num_blocks=16,
        cache_dtype=cache_dtype,
        kv_quant=kv_quant,
    )
    q_type = tensor_type(VectorType(DType.BFLOAT16, (8,)), (tokens, 24, 32))
    state_type = cache.ref_type
    layer_type = tensor_type(DType.INT32, ())

    q_node = Node("q", "builtin.var", (), q_type)
    s_node = Node("state", "builtin.var", (), state_type)
    l_node = Node("layer", "builtin.var", (), layer_type)
    attn_node = Node(
        "attn",
        "nn.paged_attention",
        ("q", "state", "layer"),
        q_type,
        attrs={"layout": ("seq", "head", "dim"), "scale": 0.0625, "hidden_size": 6144},
    )
    module = SimpleNamespace(node_map={"q": q_node, "state": s_node, "layer": l_node, "attn": attn_node})

    assert direct_paged_attention_supported(attn_node, module) is True
