# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Ascend c220 planar Q4_0 geometry, odd-K FP16 projections, and KV cache guards."""

from __future__ import annotations

import pytest
import torch

from flagmega import CompileOptions, Compiler, ir
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_planar_q4_parameters,
)
from flagmega.compiler.core.targets.hardware_model import load_hardware_model
from flagmega.compiler.ops.attention.codegen.triton.bindings.paged_decode import (
    _ordinary_paged_attention_call,
)
from flagmega.compiler.ops.attention.codegen.triton.bindings.paged_partial import (
    _paged_attention_partial_call,
)
from flagmega.compiler.ops.attention.codegen.triton.bindings.ragged import (
    ragged_kv_update_call,
    ragged_paged_attention_call,
)
from flagmega.compiler.ops.attention.codegen.triton.kv_cache import _cache_update_call
from flagmega.compiler.targets.ascend.machine import _ascend_f16_projection_parameters
from flagmega.errors import CodegenError, IRVerificationError
from flagmega.ir.formats.quantized import decode_native_rows
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig


@pytest.mark.parametrize(("width", "k", "cores", "expected_tile_k"), [
    (16, 3072, 48, 1024),
    (16, 5120, 48, 1024),
    (16, 7168, 48, 1024),
    (40, 5120, 40, 1024),
    (16, 2048, 48, 2048),
    (16, 4096, 48, 2048),
    (16, 6144, 48, 2048),
    (16, 8192, 48, 2048),
])
@pytest.mark.parametrize("use_hardware_model", [False, True])
def test_ascend_planar_q4_tile_k_always_divides_k(width, k, cores, expected_tile_k, use_hardware_model):
    hardware = load_hardware_model("ascend-910") if use_hardware_model else None
    params = ascend_planar_q4_parameters(width, k, cores, hardware=hardware)
    tile_k = params["planar_q4_tile_k"]
    assert tile_k == expected_tile_k
    assert tile_k >= 32
    assert (tile_k & (tile_k - 1)) == 0
    assert k % tile_k == 0


@pytest.mark.parametrize("k", [3072, 4096, 5120, 6144, 7168])
@pytest.mark.parametrize("cores", [40, 48])
def test_ascend_f16_projection_parameters_unlocks_odd_k_multiples_of_256(k, cores):
    value_t = ir.tensor_type("float32", (1, k))
    result_t = ir.tensor_type("float32", (1, 12288))
    params = _ascend_f16_projection_parameters(value_t, result_t, cores)
    assert params["planar_q4_layout"] == "tiled_transposed_f16_codes"
    assert params["planar_q4_tile_n"] == 256
    assert params["planar_q4_tile_k"] == 64
    assert k % params["planar_q4_tile_k"] == 0


@pytest.mark.parametrize("k", [3072, 5120, 7168])
def test_ascend_f16_q4_correction_simplification_and_odd_k_cpu_gemv_parity(k):
    n, bn = 128, 64
    groups = k // 32
    rng = torch.Generator().manual_seed(300 + k)
    x = torch.randn((1, k), dtype=torch.float32, generator=rng) * 0.25
    scales = (torch.randn((n, groups), generator=rng) * 0.1).to(torch.float16)
    codes = torch.randint(0, 256, (n, groups, 16), dtype=torch.uint8, generator=rng)
    w_raw = torch.cat((scales.view(torch.uint8).reshape(n, groups, 2), codes), dim=-1).reshape(n, groups * 18)
    ref = (x.double() @ decode_native_rows(w_raw, "Q4_0", logical_k=k).double().T).float()

    c4d = codes.reshape(n // bn, bn, groups, 16).permute(0, 2, 3, 1)
    s3d = scales.reshape(n // bn, bn, groups).permute(0, 2, 1).float()
    x3d = x.reshape(groups, 32)
    xlo, xhi = x3d[:, :16], x3d[:, 16:]
    delta = xhi * 0.0625 - xlo

    vp = c4d.to(torch.float16) + 256.0
    vhi = (vp.view(torch.int16) & (-64)).view(torch.float16)
    bias_simplified = -8.0 * (xlo + xhi).sum(dim=1) - 16.0 * xhi.sum(dim=1)
    bias_legacy = -8.0 * (xlo + xhi).sum(dim=1) - 256.0 * (xlo + delta).sum(dim=1)
    assert float((bias_simplified - bias_legacy).abs().max().item()) <= 1e-4

    f16_prod = vp.float() * xlo[None, :, :, None] + vhi.float() * delta[None, :, :, None]
    y_f16 = ((f16_prod.sum(dim=2) + bias_simplified[None, :, None]) * s3d).sum(dim=1).reshape(1, n)
    assert float((y_f16 - ref).abs().max().item()) <= 1e-4


def _paged_attention_module(*, cache_dtype, kv_quant=None, ragged=False):
    extra = {"max_num_seqs": 2, "max_batched_tokens": 4} if ragged else {}
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=2, head_dim=128,
        block_size=256, num_blocks=4, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant, **extra,
    )

    class Attention(ir.Module):
        def forward(self):
            seq = config.tokens if ragged else 1
            q = self.input("q", ir.tensor_type("bfloat16", (seq, 8, 128)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            out = ir.F.nn.paged_attention(
                q, state, layer, scale=128 ** -0.5, layout=("seq", "head", "dim"),
                hidden_size=8 * 128,
            )
            self.function("main", (q, state), (out,))

    return Attention(dialect="high_level", stage="imported", entry="main").build()


def _cache_update_module(*, cache_dtype, kv_quant=None, pooled_ratio=None):
    num_kv_heads = 1 if pooled_ratio is not None else 2
    head_dim = 128
    config = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=num_kv_heads, head_dim=head_dim,
        block_size=256, num_blocks=4, lanes=8,
        cache_dtype=cache_dtype, kv_quant=kv_quant, pooled_ratio=pooled_ratio,
    )

    class Update(ir.Module):
        def forward(self):
            slots = self.input("slots", ir.tensor_type("bfloat16", (1, num_kv_heads, head_dim)))
            state = self.input("state", config.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            advance = ir.F.builtin.scalar_const(ir.tensor_type("bool", ()), True)
            out = ir.F.nn.update_paged_attention_kv_cache(
                slots, state, layer, advance, cache_kind="key", layout=("seq", "head", "dim"),
            )
            self.function("main", (slots, state), (out,))

    return Update(dialect="high_level", stage="imported", entry="main").build()


@pytest.mark.parametrize(("module_factory", "match"), [
    (lambda: _paged_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", ragged=False), "quantized"),
    (lambda: _paged_attention_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64", ragged=True), "quantized"),
    (lambda: _cache_update_module(cache_dtype=ir.DType.UINT8, kv_quant="int8_g64"), "quantized"),
    (lambda: _cache_update_module(cache_dtype=ir.DType.BFLOAT16, pooled_ratio=4), "pooled"),
])
def test_ascend_compiler_rejects_int8_g64_and_pooled_kv_caches(module_factory, match):
    with pytest.raises(IRVerificationError, match=match):
        Compiler(CompileOptions(target="ascend-910")).compile(module_factory())


def _plain_buffer(arg, shape, dtype, *, lanes=1):
    strides = []
    stride = lanes
    for extent in reversed(shape):
        strides.append(stride)
        stride *= extent
    strides.reverse()
    return {
        "runtime_argument": arg,
        "abi": {
            "logical_shape": list(shape),
            "local_capacity_shape": list(shape),
            "active_shape_expressions": [str(dim) for dim in shape],
            "scalar_dtype": dtype,
            "scalar_lane_count": lanes,
            "scalar_lane_shape": [lanes] if lanes > 1 else [],
            "scalar_storage_strides": strides,
            "coordinate_space": "canonical_global",
            "logical_coordinate_expressions": [f"local_coord_{i}" for i in range(len(shape))],
            "owner_count": 1,
            "memory_sharing_scope": "chip",
            "alignment_bytes": 16,
            "pool_byte_offset": 0,
            "storage": "buffer",
        },
    }


def _state_buffers(cache_shape, cache_dtype, *, lanes=8):
    return [
        _plain_buffer("kv_cache", cache_shape, cache_dtype, lanes=lanes),
        _plain_buffer("qsl", (2,), "int32"),
        _plain_buffer("seq_lens", (1,), "int32"),
        _plain_buffer("slot_map", (1,), "int64"),
        _plain_buffer("block_table", (1, cache_shape[0]), "int32"),
    ]


def test_ascend_attention_renderers_fail_closed_on_int8_g64_and_pooled_cache():
    layer_id = {
        "formal": "layer_id",
        "buffers": [{"runtime_argument": "0", "abi": {"storage": "scalar", "scalar_dtype": "int32"}}],
    }
    advance = {
        "formal": "advance_sequence",
        "buffers": [{"runtime_argument": "True", "abi": {"storage": "scalar", "scalar_dtype": "bool"}}],
    }

    for cache_shape, cache_dtype, pooled_ratio, match in (
        ((4, 1, 2, 264, 2, 16), "uint8", None, "int8_g64"),
        ((4, 1, 1, 68, 2, 16), "bfloat16", 4, "pooled"),
    ):
        state_cfg = PagedAttentionStateConfig(
            num_layers=1, num_kv_heads=2, head_dim=128, block_size=256, num_blocks=4, lanes=8,
            cache_dtype=ir.DType.UINT8 if cache_dtype == "uint8" else ir.DType.BFLOAT16,
            kv_quant="int8_g64" if cache_dtype == "uint8" else None,
            pooled_ratio=pooled_ratio,
        )
        update_raw = {
            "kv_cache_forbid_quantized_or_pooled": True,
            "family": "update_paged_attention_kv_cache",
            "variant": "decode_local",
            "parameters": {"elements_per_program": 256},
            "semantic_attrs": {"layout": ("seq", "head", "dim"), "cache_kind": "key"},
            "inputs": [
                {"formal": "slots", "buffers": [_plain_buffer("slots", (1, 2, 128), "bfloat16")]},
                {"formal": "state", "type": state_cfg.ref_type.to_data(), "buffers": _state_buffers(cache_shape, cache_dtype)},
                layer_id,
                advance,
            ],
            "outputs": [],
        }
        with pytest.raises(CodegenError, match=match):
            _cache_update_call(update_raw)

    for cache_shape, cache_dtype, match in (
        ((4, 1, 2, 264, 2, 16), "uint8", "int8_g64"),
        ((4, 1, 1, 68, 2, 16), "bfloat16", "two-plane"),
    ):
        ragged_state = {"formal": "state", "buffers": _state_buffers(cache_shape, cache_dtype)}
        with pytest.raises(CodegenError, match=match):
            ragged_kv_update_call({
                "kv_cache_forbid_quantized_or_pooled": True,
                "semantic_op": "nn.update_paged_attention_kv_cache",
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "cache_kind": "key"},
                "inputs": [
                    {"formal": "slots", "buffers": [_plain_buffer("slots", (1, 2, 128), "bfloat16")]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [],
            })
        with pytest.raises(CodegenError, match=match):
            ragged_paged_attention_call({
                "kv_cache_forbid_quantized_or_pooled": True,
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 8, 16), "bfloat16", lanes=8)]}],
            })
        with pytest.raises(CodegenError, match=match):
            _ordinary_paged_attention_call({
                "parameters": {"d_chunk": 64, "token_tile": 32, "num_warps": 4},
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125, "probability_rounding": "none"},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [{"formal": "result", "buffers": [_plain_buffer("out", (1, 8, 16), "bfloat16", lanes=8)]}],
                "workspaces": [],
            })
        with pytest.raises(CodegenError, match=match):
            _paged_attention_partial_call({
                "variant": "decode_t32",
                "parameters": {"token_tile": 32},
                "semantic_attrs": {"layout": ("seq", "head", "dim"), "scale": 0.125, "split_hierarchy_axis": 0, "split_count": 2},
                "inputs": [
                    {"formal": "q", "buffers": [_plain_buffer("q", (1, 8, 16), "bfloat16", lanes=8)]},
                    ragged_state,
                    layer_id,
                ],
                "outputs": [
                    {"formal": "result_0", "buffers": [_plain_buffer("pmax", (1, 8, 1), "float32")]},
                    {"formal": "result_1", "buffers": [_plain_buffer("psum", (1, 8, 1), "float32")]},
                    {"formal": "result_2", "buffers": [_plain_buffer("pacc", (1, 8, 128), "float32")]},
                ],
            })
