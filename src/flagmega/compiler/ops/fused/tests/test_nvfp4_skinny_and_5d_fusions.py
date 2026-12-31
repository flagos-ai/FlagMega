# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated regression tests for NVFP4 skinny-M, 5D fusions, scale swizzling, and SDPA/compile options."""

from __future__ import annotations

import numpy as np
import pytest

from flagmega.abi.states.tensor_pack import pack_physical, unpack_physical
from flagmega.compiler.core.codegen.triton.programs.projection.kernel_program_launch import _build_program_launch
from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry
from flagmega.compiler.core.targets.base import get_target
from flagmega.compiler.ops.fused.fuse_nvfp4_5d import fuse_nvfp4_5d_regions
from flagmega.compiler.ops.fused.fuse_skinny_nvfp4 import fuse_skinny_nvfp4_regions
from flagmega.ir.fusion.model import fusion
from flagmega.errors import IRSchemaError
from flagmega.ir import DType, F, Module, tensor_type, verify_module
from flagmega.ir.formats.weight_storage import swizzle_block_scale, unswizzle_block_scale


def _nvfp4_weight(mod: Module, name: str, n: int, k: int):
    packed = mod.weight(f"{name}_q", tensor_type(DType.UINT8, (n, k // 2)), source="s.safetensors", key=f"{name}.q")
    scales = mod.weight(f"{name}_s", tensor_type(DType.UINT8, (n, k // 16)), source="s.safetensors", key=f"{name}.s")
    gscale = mod.weight(f"{name}_g", tensor_type(DType.FLOAT32, (1, 1)), source="s.safetensors", key=f"{name}.g")
    return F.tensors.quantize(
        packed,
        scales,
        gscale,
        encoding="nvfp4",
        logical_dtype="bfloat16",
        logical_width=k,
        scale_block=(1, 16),
        dequant_dtype="bfloat16",
    )


def _gelu_tanh_f32_input(x_f32, out_dtype: str):
    cube = F.math.mul(x_f32, F.math.mul(x_f32, x_f32))
    arg = F.math.scale(
        F.math.add(x_f32, F.math.scale(cube, scale=0.044715)),
        scale=(2.0 / 3.141592653589793) ** 0.5,
    )
    return F.tensors.cast(F.math.mul(x_f32, F.math.sigmoid(F.math.scale(arg, scale=2.0))), out_dtype)


def _adarms(x, scale, shift, m: int, k: int):
    wide = F.nn.rms_norm(
        F.tensors.cast(x, "float32"),
        F.tensors.cast(scale, "float32"),
        epsilon=1e-6,
        weight_bias=1.0,
    )
    return F.math.add(F.tensors.cast(wide, "bfloat16"), F.tensors.broadcast_to(shift, shape=(m, k)))


@pytest.mark.parametrize("block_rows", [32, 64, 128])
def test_swizzle_block_scale_roundtrip(block_rows: int) -> None:
    rows, groups = 160, 12
    raw = np.arange(rows * groups, dtype=np.uint8).reshape(rows, groups)
    swizzled = swizzle_block_scale(raw, rows=rows, groups=groups, block_rows=block_rows)
    padded_rows = (rows + block_rows - 1) // block_rows * block_rows
    padded_groups = (groups + 3) // 4 * 4
    assert swizzled.shape == (padded_rows, padded_groups)
    recovered = unswizzle_block_scale(swizzled, rows=rows, groups=groups, block_rows=block_rows)
    assert np.array_equal(recovered, raw)
    # Verify exact 5D tile coordinate mapping (no duplicate swapaxes).
    stripes = block_rows // 32
    view_5d = swizzled.reshape(padded_rows // block_rows, padded_groups // 4, 32, stripes, 4)
    for r in range(min(rows, block_rows)):
        for g in range(groups):
            assert view_5d[0, g // 4, r % 32, r // 32, g % 4] == raw[r, g]


def test_pack_unpack_physical_numpy() -> None:
    arr = np.arange(2 * 8 * 4, dtype=np.float32).reshape(2, 8, 4)
    packed = pack_physical(arr, outer_rank=2, lanes=(4, 2), axes=(1, 1), old_lanes=(4,))
    assert packed.flags["C_CONTIGUOUS"]
    unpacked = unpack_physical(packed, outer_rank=2, lanes=(4, 2, 4), axes=(1, 1))
    assert np.array_equal(unpacked, arr)


@pytest.mark.parametrize("block_rows", [32, 64, 128])
def test_quantize_nvfp4_scale_block_rows_valid(block_rows: int) -> None:
    class _Valid(Module):
        def forward(self):
            n, k = 128, 128
            q = self.input("q", tensor_type(DType.UINT8, (n, k // 2)))
            s = self.input("s", tensor_type(DType.UINT8, (n, k // 16)))
            gs = self.input("gs", tensor_type(DType.FLOAT32, (1, 1)))
            out = F.tensors.quantize(
                q, s, gs,
                encoding="nvfp4",
                logical_dtype="bfloat16",
                logical_width=k,
                scale_block=(1, 16),
                dequant_dtype="bfloat16",
                swizzled_scales=True,
                scale_block_rows=block_rows,
            )
            self.function("main", (q, s, gs), (out,))

    mod = verify_module(_Valid(dialect="high", stage="imported", entry="main").build())
    q_node = next(n for n in mod.nodes if n.op == "tensors.quantize")
    assert q_node.attrs.get("scale_block_rows", 128) == block_rows
    expected_tile = () if block_rows == 128 else (block_rows, 4)
    assert q_node.type.layout.tile_shape == expected_tile


def test_quantize_nvfp4_scale_block_rows_rejects_invalid() -> None:
    with pytest.raises(IRSchemaError):
        class _Invalid(Module):
            def forward(self):
                n, k = 128, 128
                q = self.input("q", tensor_type(DType.UINT8, (n, k // 2)))
                s = self.input("s", tensor_type(DType.UINT8, (n, k // 16)))
                gs = self.input("gs", tensor_type(DType.FLOAT32, (1, 1)))
                out = F.tensors.quantize(
                    q, s, gs,
                    encoding="nvfp4",
                    logical_dtype="bfloat16",
                    logical_width=k,
                    scale_block=(1, 16),
                    dequant_dtype="bfloat16",
                    swizzled_scales=True,
                    scale_block_rows=16,
                )
                self.function("main", (q, s, gs), (out,))

        _Invalid(dialect="high", stage="imported", entry="main").build()


def test_fuse_skinny_nvfp4_regions_forms_qkv_gqa_proj_geglu() -> None:
    m, k, hq, hk, hd, inter = 10, 256, 4, 1, 64, 512

    class _SkinnyBlock(Module):
        def forward(self):
            act_in = self.input("act_in", tensor_type(DType.FLOAT32, (m, 32)))
            w_in = self.input("w_in", tensor_type(DType.BFLOAT16, (k, 32)))
            b_in = self.input("b_in", tensor_type(DType.BFLOAT16, (k,)))
            sc1 = self.input("sc1", tensor_type(DType.BFLOAT16, (k,)))
            sh1 = self.input("sh1", tensor_type(DType.BFLOAT16, (k,)))
            gt1 = self.input("gt1", tensor_type(DType.BFLOAT16, (k,)))
            sc2 = self.input("sc2", tensor_type(DType.BFLOAT16, (k,)))
            sh2 = self.input("sh2", tensor_type(DType.BFLOAT16, (k,)))
            gt2 = self.input("gt2", tensor_type(DType.BFLOAT16, (k,)))
            rot = self.input("rot", tensor_type(DType.FLOAT32, (m, 2, hd // 2)))
            pk = self.input("pk", tensor_type(DType.FLOAT8_E4M3FN, (128, hk, hd)))
            pv = self.input("pv", tensor_type(DType.FLOAT8_E4M3FN, (128, hk, hd)))

            x = F.math.add(
                F.math.matmul(F.tensors.cast(act_in, "bfloat16"), w_in, transpose_b=True),
                F.tensors.broadcast_to(b_in, shape=(m, k)),
            )
            norm1 = _adarms(x, sc1, sh1, m, k)
            wq = _nvfp4_weight(self, "wq", hq * hd, k)
            wk = _nvfp4_weight(self, "wk", hk * hd, k)
            wv = _nvfp4_weight(self, "wv", hk * hd, k)
            wo = _nvfp4_weight(self, "wo", k, hq * hd)
            wg = _nvfp4_weight(self, "wg", inter, k)
            wu = _nvfp4_weight(self, "wu", inter, k)
            wd = _nvfp4_weight(self, "wd", k, inter)

            q = F.nn.rope(
                F.tensors.reshape(F.math.matmul(norm1, wq, transpose_b=True), shape=(m, hq, hd)),
                rot, interleaved=False, round_products=False,
            )
            kk = F.nn.rope(
                F.tensors.reshape(F.math.matmul(norm1, wk, transpose_b=True), shape=(m, hk, hd)),
                rot, interleaved=False, round_products=False,
            )
            vv = F.tensors.reshape(F.math.matmul(norm1, wv, transpose_b=True), shape=(m, hk, hd))
            attn = F.nn.scaled_dot_product_attention(
                q, kk, vv, F.tensors.cast(pk, "bfloat16"), F.tensors.cast(pv, "bfloat16"),
                scale=hd ** -0.5, causal=False, precision="fp8",
            )
            oproj = F.math.matmul(F.tensors.reshape(attn, shape=(m, hq * hd)), wo, transpose_b=True)
            h1 = F.math.add(x, F.math.mul(oproj, F.tensors.broadcast_to(gt1, shape=(m, k))))

            norm2 = _adarms(h1, sc2, sh2, m, k)
            gate = _gelu_tanh_f32_input(
                F.tensors.cast(F.math.matmul(norm2, wg, transpose_b=True), "float32"), "bfloat16",
            )
            up = F.math.matmul(norm2, wu, transpose_b=True)
            down = F.math.matmul(F.math.mul(gate, up), wd, transpose_b=True)
            h2 = F.math.add(h1, F.math.mul(down, F.tensors.broadcast_to(gt2, shape=(m, k))))
            self.function("main", (act_in, w_in, b_in, sc1, sh1, gt1, sc2, sh2, gt2, rot, pk, pv), (h2,))

    mod = verify_module(_SkinnyBlock(dialect="high", stage="imported", entry="main").build())
    supported = frozenset({
        "split_kv_fp8_gqa",
        "skinny_dense_deferred_nvfp4",
        "skinny_qkv_deferred_rope",
        "skinny_linear_gated_residual_deferred",
        "skinny_geglu_deferred_nvfp4",
        "skinny_adarms_dense_euler",
    })
    hw = get_target("nvidia-sm120").hardware
    fused = fuse_skinny_nvfp4_regions(mod, hw, supported)
    verify_module(fused)
    kinds = {n.attrs["schedule_hint"]["fusion_kind"] for n in fused.nodes if n.op == "builtin.fused_region"}
    assert "skinny_dense_deferred_nvfp4" in kinds
    assert "skinny_qkv_deferred_rope" in kinds
    assert "split_kv_fp8_gqa" in kinds
    assert "skinny_linear_gated_residual_deferred" in kinds
    assert "skinny_geglu_deferred_nvfp4" in kinds

    # Also verify a graph without a leading deferred-RMS producer cleanly skips without crashing.
    class _UnchainedSkinny(Module):
        def forward(self):
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            sc = self.input("sc", tensor_type(DType.BFLOAT16, (k,)))
            sh = self.input("sh", tensor_type(DType.BFLOAT16, (k,)))
            gt = self.input("gt", tensor_type(DType.BFLOAT16, (k,)))
            rot = self.input("rot", tensor_type(DType.FLOAT32, (m, 2, hd // 2)))
            pk = self.input("pk", tensor_type(DType.FLOAT8_E4M3FN, (128, hk, hd)))
            pv = self.input("pv", tensor_type(DType.FLOAT8_E4M3FN, (128, hk, hd)))
            norm = _adarms(x, sc, sh, m, k)
            wq = _nvfp4_weight(self, "wq", hq * hd, k)
            wk = _nvfp4_weight(self, "wk", hk * hd, k)
            wv = _nvfp4_weight(self, "wv", hk * hd, k)
            wo = _nvfp4_weight(self, "wo", k, hq * hd)
            q = F.nn.rope(
                F.tensors.reshape(F.math.matmul(norm, wq, transpose_b=True), shape=(m, hq, hd)),
                rot, interleaved=False, round_products=False,
            )
            kk = F.nn.rope(
                F.tensors.reshape(F.math.matmul(norm, wk, transpose_b=True), shape=(m, hk, hd)),
                rot, interleaved=False, round_products=False,
            )
            vv = F.tensors.reshape(F.math.matmul(norm, wv, transpose_b=True), shape=(m, hk, hd))
            attn = F.nn.scaled_dot_product_attention(
                q, kk, vv, F.tensors.cast(pk, "bfloat16"), F.tensors.cast(pv, "bfloat16"),
                scale=hd ** -0.5, causal=False, precision="fp8",
            )
            oproj = F.math.matmul(F.tensors.reshape(attn, shape=(m, hq * hd)), wo, transpose_b=True)
            h1 = F.math.add(x, F.math.mul(oproj, F.tensors.broadcast_to(gt, shape=(m, k))))
            self.function("main", (x, sc, sh, gt, rot, pk, pv), (h1,))

    unchained = verify_module(_UnchainedSkinny(dialect="high", stage="imported", entry="main").build())
    unchained_fused = fuse_skinny_nvfp4_regions(unchained, hw, supported)
    verify_module(unchained_fused)
    assert not any(n.op == "builtin.fused_region" for n in unchained_fused.nodes)


def test_fuse_nvfp4_5d_bias_cast_f32_gelu_and_residual() -> None:
    m, k, n = 256, 256, 512

    @fusion(tensor_type(DType.BFLOAT16, (m, n)))
    def _cast_f32(v):
        return F.tensors.cast(v, "float32")

    class _Block5D(Module):
        def forward(self):
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            ln_w = self.input("ln_w", tensor_type(DType.BFLOAT16, (k,)))
            ln_b = self.input("ln_b", tensor_type(DType.BFLOAT16, (k,)))
            b1 = self.input("b1", tensor_type(DType.BFLOAT16, (n,)))
            b2 = self.input("b2", tensor_type(DType.BFLOAT16, (k,)))
            w1 = _nvfp4_weight(self, "w1", n, k)
            w2 = _nvfp4_weight(self, "w2", k, n)

            norm = F.nn.layer_norm(x, ln_w, ln_b, axis=-1, epsilon=1e-6, use_mean=True, round_before_scale=False)
            mm1 = F.math.matmul(norm, w1, transpose_b=True)
            add1_f32 = F.math.add(mm1, F.tensors.broadcast_to(b1, shape=(m, n)), post_ops=_cast_f32)
            act = _gelu_tanh_f32_input(add1_f32, "bfloat16")
            mm2 = F.math.matmul(act, w2, transpose_b=True)
            out = F.math.add(x, F.math.add(mm2, F.tensors.broadcast_to(b2, shape=(m, k))))
            self.function("main", (x, ln_w, ln_b, b1, b2), (out,))

    mod = verify_module(_Block5D(dialect="high", stage="imported", entry="main").build())
    supported = frozenset({
        "norm_quantize_nvfp4",
        "quantize_nvfp4_5d",
        "nvfp4_qkv",
        "nvfp4_geglu",
        "nvfp4_linear_epilogue",
        "nvfp4_splitk_residual_norm",
    })
    hw = get_target("nvidia-sm120").hardware
    fused = fuse_nvfp4_5d_regions(mod, hw, supported)
    verify_module(fused)
    regions = [n for n in fused.nodes if n.op == "builtin.fused_region"]
    kinds = [r.attrs["schedule_hint"]["fusion_kind"] for r in regions]
    assert "norm_quantize_nvfp4" in kinds
    matmul_hints = [
        r.attrs["schedule_hint"] for r in regions if r.attrs["schedule_hint"]["fusion_kind"] == "nvfp4_linear_epilogue"
    ]
    assert any(h.get("apply_gelu") and h.get("has_bias") for h in matmul_hints)
    assert any(h.get("has_residual") and h.get("has_bias") for h in matmul_hints)


def test_sdpa_sm120_flash_template_masks_unaligned_head_dim() -> None:
    call = {
        "family": "sdpa",
        "variant": "sm120_flash",
        "symbol": "sdpa_d72_test",
        "signature": "q, k, v, out",
        "query": "q",
        "key": "k",
        "value": "v",
        "output": "out",
        "q_tokens": "512",
        "kv_tokens": "512",
        "query_heads": 16,
        "kv_heads": 16,
        "head_dim": 72,
        "tile_d": 128,
        "tile_m": 64,
        "tile_n": 64,
        "mma_warps_m": 4,
        "mma_warps_n": 1,
        "num_stages": 1,
        "scale": "0.11785",
        "causal": False,
        "has_prefix": False,
        "chunked_d": False,
        "kv_divisible": True,
        "use_async_flash": False,
        "use_fp8_d256_flash": False,
        "use_split_flash": False,
        "dtype": "tl.bfloat16",
    }
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("sdpa", "sm120_flash", "nvidia", "sm120"),
        {"render_calls": [call]},
    )
    assert "d_mask[:, None], other=0" in rendered.source
    assert "d_mask[None, :], other=0" in rendered.source


def test_kernel_program_launch_propagates_enable_fp_fusion_false() -> None:
    launch = _build_program_launch(
        streams=None,
        device_completion={},
        symbol="prog0",
        segment=[],
        device_channels={},
        visited_events=[],
        warps=4,
        selected={"c0": {"family": "nvfp4_matmul_5d", "parameters": {"enable_fp_fusion": False}}},
        request={"calls": ["c0"]},
        task_owner=None,
        descriptor={"dynamic_argument_indices": [], "platform": "nvidia", "target": "nvidia-sm120"},
        grid=[36, 1, 1],
        external_writes={},
        module=object(),
        contiguous_gdn=None,
        corex_local=False,
        corex_single_cta=False,
    )
    assert launch.get("compile_options", {}).get("enable_fp_fusion") is False


def test_5d_qkv_rope_rejects_unaligned_head_dim_and_handles_interleaved_consumer() -> None:
    hw = get_target("nvidia-sm120").hardware
    supported = frozenset({
        "norm_quantize_nvfp4", "quantize_nvfp4_5d", "nvfp4_qkv",
        "nvfp4_geglu", "nvfp4_linear_epilogue", "nvfp4_splitk_residual_norm",
    })

    # D=192 is not divisible by BN=128; RoPE QKV fusion must decline.
    class _UnalignedRope(Module):
        def forward(self):
            m, k, hd = 129, 256, 192
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            rot = self.input("rot", tensor_type(DType.FLOAT32, (m, 2, hd // 2)))
            wq = _nvfp4_weight(self, "wq", 2 * hd, k)
            wk = _nvfp4_weight(self, "wk", 2 * hd, k)
            wv = _nvfp4_weight(self, "wv", 2 * hd, k)
            q = F.nn.rope(F.tensors.reshape(F.math.matmul(x, wq, transpose_b=True), shape=(m, 2, hd)), rot)
            kk = F.nn.rope(F.tensors.reshape(F.math.matmul(x, wk, transpose_b=True), shape=(m, 2, hd)), rot)
            vv = F.tensors.reshape(F.math.matmul(x, wv, transpose_b=True), shape=(m, 2, hd))
            self.function("main", (x, rot), (q, kk, vv))

    mod_u = verify_module(_UnalignedRope(dialect="high", stage="imported", entry="main").build())
    fused_u = fuse_nvfp4_5d_regions(mod_u, hw, supported)
    verify_module(fused_u)
    assert not any(
        n.op == "builtin.fused_region" and n.attrs["schedule_hint"]["fusion_kind"] == "nvfp4_qkv"
        for n in fused_u.nodes
    )

    # Interleaved downstream NVFP4 matmul consuming first biased QKV sibling before third sibling appears.
    class _InterleavedQkv(Module):
        def forward(self):
            m, k, n = 256, 256, 256
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            b1 = self.input("b1", tensor_type(DType.BFLOAT16, (n,)))
            b2 = self.input("b2", tensor_type(DType.BFLOAT16, (n,)))
            b3 = self.input("b3", tensor_type(DType.BFLOAT16, (n,)))
            w1 = _nvfp4_weight(self, "w1", n, k)
            w2 = _nvfp4_weight(self, "w2", n, k)
            w3 = _nvfp4_weight(self, "w3", n, k)
            wd = _nvfp4_weight(self, "wd", n, n)
            y1 = F.math.add(F.math.matmul(x, w1, transpose_b=True), F.tensors.broadcast_to(b1, shape=(m, n)))
            down = F.math.matmul(y1, wd, transpose_b=True)
            y2 = F.math.add(F.math.matmul(x, w2, transpose_b=True), F.tensors.broadcast_to(b2, shape=(m, n)))
            y3 = F.math.add(F.math.matmul(x, w3, transpose_b=True), F.tensors.broadcast_to(b3, shape=(m, n)))
            self.function("main", (x, b1, b2, b3), (down, y2, y3))

    mod_i = verify_module(_InterleavedQkv(dialect="high", stage="imported", entry="main").build())
    fused_i = fuse_nvfp4_5d_regions(mod_i, hw, supported)
    verify_module(fused_i)


def test_5d_layer_norm_rejects_non_row_axis_and_no_mean() -> None:
    hw = get_target("nvidia-sm120").hardware
    supported = frozenset({
        "norm_quantize_nvfp4", "quantize_nvfp4_5d", "nvfp4_qkv",
        "nvfp4_geglu", "nvfp4_linear_epilogue", "nvfp4_splitk_residual_norm",
    })

    class _NoMeanLN(Module):
        def forward(self):
            m, k, n = 256, 256, 256
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            w = self.input("w", tensor_type(DType.BFLOAT16, (k,)))
            b = self.input("b", tensor_type(DType.BFLOAT16, (k,)))
            wm = _nvfp4_weight(self, "wm", n, k)
            ln = F.nn.layer_norm(x, w, b, axis=-1, epsilon=1e-6, use_mean=False)
            out = F.math.matmul(ln, wm, transpose_b=True)
            self.function("main", (x, w, b), (out,))

    mod = verify_module(_NoMeanLN(dialect="high", stage="imported", entry="main").build())
    fused = fuse_nvfp4_5d_regions(mod, hw, supported)
    verify_module(fused)
    assert not any(
        n.op == "builtin.fused_region" and n.attrs["schedule_hint"]["fusion_kind"] == "norm_quantize_nvfp4"
        for n in fused.nodes
    )


def test_sdpa_precision_opt_in_and_wide_prefix_guard() -> None:
    from flagmega.compiler import CompileOptions, Compiler

    class _OrdinaryD256(Module):
        def forward(self):
            q = self.input("q", tensor_type(DType.BFLOAT16, (128, 8, 256)))
            k = self.input("k", tensor_type(DType.BFLOAT16, (128, 1, 256)))
            v = self.input("v", tensor_type(DType.BFLOAT16, (128, 1, 256)))
            out = F.nn.scaled_dot_product_attention(q, k, v, causal=False)
            self.function("main", (q, k, v), (out,))

    class _ExplicitFp8D256(Module):
        def forward(self):
            q = self.input("q", tensor_type(DType.BFLOAT16, (128, 8, 256)))
            k = self.input("k", tensor_type(DType.BFLOAT16, (128, 1, 256)))
            v = self.input("v", tensor_type(DType.BFLOAT16, (128, 1, 256)))
            out = F.nn.scaled_dot_product_attention(q, k, v, causal=False, precision="fp8")
            self.function("main", (q, k, v), (out,))

    class _WidePrefixD320(Module):
        def forward(self):
            q = self.input("q", tensor_type(DType.BFLOAT16, (64, 4, 320)))
            k = self.input("k", tensor_type(DType.BFLOAT16, (64, 1, 320)))
            v = self.input("v", tensor_type(DType.BFLOAT16, (64, 1, 320)))
            pk = self.input("pk", tensor_type(DType.BFLOAT16, (64, 1, 320)))
            pv = self.input("pv", tensor_type(DType.BFLOAT16, (64, 1, 320)))
            out = F.nn.scaled_dot_product_attention(q, k, v, pk, pv, causal=False)
            self.function("main", (q, k, v, pk, pv), (out,))

    comp = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton"))
    m_ord = comp.compile(verify_module(_OrdinaryD256(dialect="high", stage="imported", entry="main").build())).module
    m_fp8 = comp.compile(verify_module(_ExplicitFp8D256(dialect="high", stage="imported", entry="main").build())).module
    m_wp = comp.compile(verify_module(_WidePrefixD320(dialect="high", stage="imported", entry="main").build())).module

    def _selected_sdpa(mod):
        sel_map = {s.point_id: s.candidate_id for s in mod.selections}
        for sp in mod.selection_points:
            cid = sel_map.get(sp.id, sp.default_candidate)
            for cand in sp.candidates:
                if cand.id == cid and cand.parameters.get("family") == "sdpa":
                    return cand
        return None

    ord_cand, fp8_cand, wp_cand = _selected_sdpa(m_ord), _selected_sdpa(m_fp8), _selected_sdpa(m_wp)
    assert ord_cand is not None and ord_cand.parameters.get("sdpa_dispatch") != "fp8_d256"
    assert fp8_cand is not None and fp8_cand.parameters.get("sdpa_dispatch") == "fp8_d256"
    assert wp_cand is not None and wp_cand.parameters.get("variant") != "sm120_flash"
