# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for Ascend c220 planar Q4_0 geometry, odd-K FP16 projections, and KV cache guards."""

from __future__ import annotations

import pytest
import torch

from flagmega import CompileOptions, Compiler, ir
from flagmega.artifacts import load_artifact, write_artifact
from flagmega.cli import main as cli_main
from flagmega.compiler.core.codegen.triton.families.platforms.ascend.c220.geometry import (
    ascend_planar_q4_parameters,
)
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.compiler.core.importer import checkpoint_from_path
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

    for cache_shape, cache_dtype, pooled_ratio, match in (
        ((4, 1, 2, 264, 2, 16), "uint8", None, "int8_g64"),
        ((4, 1, 1, 68, 2, 16), "bfloat16", 4, "two-plane"),
    ):
        state_cfg = PagedAttentionStateConfig(
            num_layers=1, num_kv_heads=2, head_dim=128, block_size=256, num_blocks=4, lanes=8,
            cache_dtype=ir.DType.UINT8 if cache_dtype == "uint8" else ir.DType.BFLOAT16,
            kv_quant="int8_g64" if cache_dtype == "uint8" else None,
            pooled_ratio=pooled_ratio,
        )
        ragged_state = {
            "formal": "state",
            "type": state_cfg.ref_type.to_data(),
            "buffers": _state_buffers(cache_shape, cache_dtype),
        }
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


def _readonly_q4_projection_module(n: int, k: int, *, dtype: str = "float32", readonly: bool = True):
    groups = k // 32

    class Q4Projection(ir.Module):
        def forward(self):
            x = self.input("x", ir.tensor_type(dtype, (1, k)))
            if readonly:
                w = self.weight(
                    "w", ir.tensor_type("uint8", (n, groups * 18)), source="checkpoint", key="proj.weight",
                )
            else:
                w = self.input("w", ir.tensor_type("uint8", (n, groups * 18)))
            q = ir.F.tensors.quantize(
                w, encoding="q4_0", native_encoding="Q4_0", logical_dtype=dtype, logical_width=k,
            )
            out = ir.F.math.matmul(x, q, transpose_b=True)
            self.function("main", (x,) if readonly else (x, w), (out,))

    return Q4Projection(dialect="high_level", stage="imported", entry="main").build()


def _make_q4_raw_weight(n: int, k: int, seed: int) -> torch.Tensor:
    groups = k // 32
    rng = torch.Generator().manual_seed(seed)
    scales = (torch.randn((n, groups), generator=rng) * 0.1).to(torch.float16)
    codes = torch.randint(0, 256, (n, groups, 16), dtype=torch.uint8, generator=rng)
    return torch.cat(
        (scales.view(torch.uint8).reshape(n, groups, 2), codes), dim=-1,
    ).reshape(n, groups * 18).contiguous()


@pytest.mark.parametrize(
    ("n", "k", "expected_layout", "expected_tile_n", "expected_tile_k", "expected_row_bytes", "expected_call"),
    [
        (16, 3072, "matrix", None, 1024, (3072 // 32) * 18, "_ascend_planar_q4_matrix("),
        (12288, 3072, "tiled_transposed_f16_codes", 256, 64, (3072 // 32) * 34, "_ascend_planar_q4_k_major("),
        (3072, 512, "tiled_k_major", 64, 256, (512 // 32) * 18, "_ascend_planar_q4_k_major("),
    ],
)
def test_ascend_readonly_q4_projection_selects_planar_kernel_and_repacks_weights(
    tmp_path, n, k, expected_layout, expected_tile_n, expected_tile_k, expected_row_bytes, expected_call,
):
    from safetensors.torch import save_file

    mod = _readonly_q4_projection_module(n, k, dtype="float32", readonly=True)
    options = CompileOptions(target="ascend-910", topology="ascend-910c-24aic")
    planned = Compiler(options).compile(mod, stop_after="plan-layout").module
    q_node = next(node for node in planned.nodes if node.op == "tensors.quantize")
    assert q_node.attrs["planar_layout"] == expected_layout
    assert q_node.attrs.get("planar_tile_n") == expected_tile_n
    assert q_node.type.layout.kind == "tiled_panel"
    assert q_node.type.layout.opaque_tag == expected_layout

    compiled = Compiler(options).compile(mod).module
    assert any("quantized_matmul_ascend_planar_q4_0" in kd.name for kd in compiled.kernel_definitions)
    assert not any("quantized_matmul_portable" in kd.name for kd in compiled.kernel_definitions)
    repack_nodes = [
        rn for recipe in compiled.constant_recipes for rn in recipe.nodes if rn.op == "tensors.repack"
    ]
    assert len(repack_nodes) == 1
    assert repack_nodes[0].attrs["transform"] == "planar_q4_0"
    assert repack_nodes[0].attrs["options"]["layout"] == expected_layout
    assert repack_nodes[0].attrs["options"].get("tile_n") == expected_tile_n

    w_raw = _make_q4_raw_weight(n, k, seed=700 + n)
    x = torch.randn((1, k), dtype=torch.float32, generator=torch.Generator().manual_seed(42)) * 0.25
    resolver = DictWeightResolver({"proj.weight": w_raw})
    ref_out = TorchEvaluator(resolver).run(mod, {"x": x})[0]
    planar_out = TorchEvaluator(resolver).run(planned, {"x": x})[0]
    assert float((ref_out - planar_out).abs().max().item()) == 0.0

    ckpt_path = tmp_path / f"proj_{n}_{k}.safetensors"
    save_file({"proj.weight": w_raw}, str(ckpt_path))
    art_dir = tmp_path / f"artifact_{n}_{k}"
    write_artifact(
        compiled, art_dir, target="ascend-910", checkpoint=checkpoint_from_path(ckpt_path), emit_executable=True,
    )
    load_artifact(art_dir)

    rdata = (art_dir / "assets" / "rdata.bin").read_bytes()
    assert len(rdata) == n * expected_row_bytes
    src = (art_dir / "program_sources" / "flagmega_main_program_0.py").read_text()
    assert "# flagmega-kernel: quantized_matmul/ascend_planar_q4_0 platform=ascend architecture=c220" in src
    assert "# flagmega-kernel: quantized_matmul/portable" not in src
    assert expected_call in src
    assert f", {expected_tile_k}," in src or f", {expected_tile_k})" in src
    if expected_layout == "tiled_transposed_f16_codes":
        assert "'enable_ubuf_saving': True" in src
        assert "False, 1, True," in src


def test_ascend_runtime_q4_projection_stays_on_portable_kernel(tmp_path):
    mod = _readonly_q4_projection_module(16, 3072, dtype="float32", readonly=False)
    compiled = Compiler(CompileOptions(target="ascend-910", topology="ascend-910c-24aic")).compile(mod).module
    assert any("quantized_matmul_portable" in kd.name for kd in compiled.kernel_definitions)
    assert not any("ascend_planar_q4_0" in kd.name for kd in compiled.kernel_definitions)


def _pooled_sparse_index_select_module():
    cfg = PagedAttentionStateConfig(
        num_layers=1, num_kv_heads=1, head_dim=128,
        block_size=256, num_blocks=4, lanes=8,
        cache_dtype=ir.DType.BFLOAT16, pooled_ratio=4,
    )

    class Sparse(ir.Module):
        def forward(self):
            q = self.input("q", ir.tensor_type("bfloat16", (1, 4, 128)))
            state = self.input("state", cfg.ref_type)
            layer = ir.F.builtin.scalar_const(ir.tensor_type("int32", ()), 0)
            norm = self.input("norm", ir.tensor_type("float32", (128,)))
            out = ir.F.nn.sparse_index_select(
                q, state, layer, norm,
                topk=16, pool_size=4, tail=True, query_block=1,
                rotary_dim=64, theta=10000.0, epsilon=1e-6,
            )
            self.function("main", (q, state, norm), (out,))

    return Sparse(dialect="high_level", stage="imported", entry="main").build()


def test_ascend_resume_and_emit_code_reject_pooled_sparse_bufferized_tir(tmp_path, monkeypatch):
    from flagmega.compiler.targets.ascend import machine as ascend_machine

    mod = _pooled_sparse_index_select_module()
    with pytest.raises(IRVerificationError, match="pooled"):
        Compiler(CompileOptions(target="ascend-910")).compile(mod)

    # Produce a pre-guard bufferized_tir checkpoint, then restore the Ascend verifier.
    with monkeypatch.context() as ctx:
        ctx.setattr(ascend_machine, "_verify_ascend_module_states", lambda _module: None)
        bufferized = Compiler(CompileOptions(target="ascend-910")).compile(mod).module
    assert bufferized.stage == "bufferized_tir"

    with pytest.raises(IRVerificationError, match="pooled"):
        Compiler(CompileOptions(target="ascend-910")).compile(bufferized)

    ir_path = ir.emit_module(bufferized, tmp_path / "pooled_bufferized.py")
    resume_out = tmp_path / "resume_artifact"
    assert cli_main([
        "resume", "--input", str(ir_path), "--target", "ascend-910",
        "--emit-executable", "--output", str(resume_out),
    ]) == 10
    assert not resume_out.exists()

    emit_out = tmp_path / "emit_artifact"
    assert cli_main([
        "stage", "emit-code", "--input", str(ir_path), "--target", "ascend-910", "--output", str(emit_out),
    ]) == 10
    assert not emit_out.exists()
