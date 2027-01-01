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
from flagmega.compiler.ops.fused.fuse_quantized_activations import form_quantized_activation_regions
from flagmega.compiler.ops.fused.fuse_skinny_nvfp4 import fuse_skinny_nvfp4_regions
from flagmega.compiler.ops.fused.fuse_structured_regions import form_structured_fused_regions
from flagmega.ir.fusion.model import fusion
from flagmega.errors import IRSchemaError
from flagmega.ir import DType, DimVar, F, Module, tensor_type, verify_module
from flagmega.ir.formats.weight_storage import swizzle_block_scale, unswizzle_block_scale
from flagmega.ir.schemas.shape_bucket import BINDING_KEY, SPECULATIVE_VERIFY_ROLE


def _nvfp4_weight(mod: Module, name: str, n: int, k: int, *, swizzled: bool = False):
    packed = mod.weight(f"{name}_q", tensor_type(DType.UINT8, (n, k // 2)), source="s.safetensors", key=f"{name}.q")
    scale_rows = -(-n // 128) * 128 if swizzled else n
    scales = mod.weight(f"{name}_s", tensor_type(DType.UINT8, (scale_rows, k // 16)), source="s.safetensors", key=f"{name}.s")
    gscale = mod.weight(f"{name}_g", tensor_type(DType.FLOAT32, (1, 1)), source="s.safetensors", key=f"{name}.g")
    return F.tensors.quantize(
        packed, scales, gscale, encoding="nvfp4", logical_dtype="bfloat16",
        logical_width=k, scale_block=(1, 16), dequant_dtype="bfloat16", swizzled_scales=swizzled,
    )


@pytest.mark.parametrize("transactional", [True, False])
@pytest.mark.parametrize("max_tokens", [15, 32])
def test_nvfp4_activation_scale_is_independent_of_verification_width(transactional: bool, max_tokens: int) -> None:
    class Projection(Module):
        def forward(self):
            value = self.input("x", tensor_type("bfloat16", (DimVar("tokens", 1, max_tokens), 2048)))
            weight = _nvfp4_weight(self, "weight", 512, 2048)
            self.function("main", (value,), (F.math.matmul(value, weight, transpose_b=True),))

    metadata = {"speculative_state_abi": 1, BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE}} if transactional else {}
    module = Projection(dialect="high_level", stage="distributed", entry="main", metadata=metadata).build()
    rewritten = form_quantized_activation_regions(
        module, get_target("nvidia-sm120").hardware,
        supported_kinds={"quantize_nvfp4"}, w4a4_variants=("sm120_nvfp4_mma_w4a4",),
    )
    quantize, = (node for node in rewritten.nodes
                 if (node.attrs.get("schedule_hint") or {}).get("fusion_kind") == "quantize_nvfp4")
    assert quantize.attrs["schedule_hint"]["per_tensor_scale"] is (max_tokens == 32 and not transactional)


def _gelu_tanh_f32_input(x_f32, out_dtype: str):
    cube = F.math.mul(x_f32, F.math.mul(x_f32, x_f32))
    cubic = F.math.add(x_f32, F.math.scale(cube, scale=0.044715))
    arg = F.math.scale(cubic, scale=(2.0 / 3.141592653589793) ** 0.5)
    return F.tensors.cast(F.math.mul(x_f32, F.math.sigmoid(F.math.scale(arg, scale=2.0))), out_dtype)


def _adarms(x, scale, shift, m: int, k: int):
    wide = F.nn.rms_norm(
        F.tensors.cast(x, "float32"), F.tensors.cast(scale, "float32"), epsilon=1e-6, weight_bias=1.0,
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


@pytest.mark.parametrize("block_rows", [16, 32, 64, 128])
def test_quantize_nvfp4_scale_block_rows(block_rows: int) -> None:
    class Quantized(Module):
        def forward(self):
            q = self.input("q", tensor_type(DType.UINT8, (128, 64)))
            s = self.input("s", tensor_type(DType.UINT8, (128, 8)))
            gs = self.input("gs", tensor_type(DType.FLOAT32, (1, 1)))
            out = F.tensors.quantize(
                q, s, gs, encoding="nvfp4", logical_dtype="bfloat16", logical_width=128,
                scale_block=(1, 16), dequant_dtype="bfloat16", swizzled_scales=True, scale_block_rows=block_rows,
            )
            self.function("main", (q, s, gs), (out,))

    if block_rows == 16:
        with pytest.raises(IRSchemaError):
            Quantized(dialect="high", stage="imported", entry="main").build()
        return
    module = verify_module(Quantized(dialect="high", stage="imported", entry="main").build())
    q_node, = (n for n in module.nodes if n.op == "tensors.quantize")
    assert q_node.attrs.get("scale_block_rows", 128) == block_rows
    assert q_node.type.layout.tile_shape == (() if block_rows == 128 else (block_rows, 4))


def test_fuse_skinny_nvfp4_regions_forms_qkv_gqa_proj_geglu() -> None:
    m, k, hq, hk, hd, inter = 10, 256, 4, 1, 64, 512

    class _SkinnyBlock(Module):
        def attention(self, x, sc, sh, gt, rot, pk, pv):
            norm = _adarms(x, sc, sh, m, k)
            qkv = []
            for name, heads in (("wq", hq), ("wk", hk), ("wv", hk)):
                weight = _nvfp4_weight(self, name, heads * hd, k)
                value = F.tensors.reshape(F.math.matmul(norm, weight, transpose_b=True), shape=(m, heads, hd))
                qkv.append(value if name == "wv" else F.nn.rope(value, rot, interleaved=False, round_products=False))
            attn = F.nn.scaled_dot_product_attention(
                *qkv, F.tensors.cast(pk, "bfloat16"), F.tensors.cast(pv, "bfloat16"),
                scale=hd ** -0.5, causal=False, precision="fp8",
            )
            wo = _nvfp4_weight(self, "wo", k, hq * hd)
            oproj = F.math.matmul(F.tensors.reshape(attn, shape=(m, hq * hd)), wo, transpose_b=True)
            return F.math.add(x, F.math.mul(oproj, F.tensors.broadcast_to(gt, shape=(m, k))))

        def attention_inputs(self):
            rot = self.input("rot", tensor_type(DType.FLOAT32, (m, 2, hd // 2)))
            pk, pv = (self.input(name, tensor_type(DType.FLOAT8_E4M3FN, (128, hk, hd))) for name in ("pk", "pv"))
            return rot, pk, pv

        def forward(self):
            act_in = self.input("act_in", tensor_type(DType.FLOAT32, (m, 32)))
            w_in = self.input("w_in", tensor_type(DType.BFLOAT16, (k, 32)))
            b_in, sc1, sh1, gt1, sc2, sh2, gt2 = (
                self.input(name, tensor_type(DType.BFLOAT16, (k,)))
                for name in ("b_in", "sc1", "sh1", "gt1", "sc2", "sh2", "gt2")
            )
            rot, pk, pv = self.attention_inputs()
            x = F.math.add(
                F.math.matmul(F.tensors.cast(act_in, "bfloat16"), w_in, transpose_b=True),
                F.tensors.broadcast_to(b_in, shape=(m, k)),
            )
            h1 = self.attention(x, sc1, sh1, gt1, rot, pk, pv)
            norm2 = _adarms(h1, sc2, sh2, m, k)
            wg, wu = (_nvfp4_weight(self, name, inter, k) for name in ("wg", "wu"))
            wd = _nvfp4_weight(self, "wd", k, inter)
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
        "skinny_dense_deferred_nvfp4", "skinny_qkv_deferred_rope",
        "skinny_linear_gated_residual_deferred", "skinny_geglu_deferred_nvfp4",
        "skinny_adarms_dense_euler",
    })
    hw = get_target("nvidia-sm120").hardware
    fused = fuse_skinny_nvfp4_regions(mod, hw, supported)
    verify_module(fused)
    kinds = {n.attrs["schedule_hint"]["fusion_kind"] for n in fused.nodes if n.op == "builtin.fused_region"}
    assert supported - {"skinny_adarms_dense_euler"} <= kinds

    # Also verify a graph without a leading deferred-RMS producer cleanly skips without crashing.
    class _UnchainedSkinny(_SkinnyBlock):
        def forward(self):
            x = self.input("x", tensor_type(DType.BFLOAT16, (m, k)))
            sc, sh, gt = (self.input(name, tensor_type(DType.BFLOAT16, (k,))) for name in ("sc", "sh", "gt"))
            rot, pk, pv = self.attention_inputs()
            h1 = self.attention(x, sc, sh, gt, rot, pk, pv)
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
        "norm_quantize_nvfp4", "quantize_nvfp4_5d", "nvfp4_qkv",
        "nvfp4_geglu", "nvfp4_linear_epilogue", "nvfp4_splitk_residual_norm",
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
        "family": "sdpa", "variant": "sm120_flash",
        "symbol": "sdpa_d72_test", "signature": "q, k, v, out",
        "query": "q", "key": "k",
        "value": "v", "output": "out",
        "q_tokens": "512", "kv_tokens": "512",
        "query_heads": 16, "kv_heads": 16,
        "head_dim": 72, "tile_d": 128,
        "tile_m": 64, "tile_n": 64,
        "mma_warps_m": 4, "mma_warps_n": 1,
        "num_stages": 1, "scale": "0.11785",
        "causal": False, "has_prefix": False,
        "chunked_d": False, "kv_divisible": True,
        "use_async_flash": False, "use_fp8_d256_flash": False,
        "use_split_flash": False, "dtype": "tl.bfloat16",
    }
    rendered = TritonTemplateRegistry().render_kernel(
        KernelTemplateSpec("sdpa", "sm120_flash", "nvidia", "sm120"),
        {"render_calls": [call]},
    )
    assert "d_mask[:, None], other=0" in rendered.source
    assert "d_mask[None, :], other=0" in rendered.source


def test_kernel_program_launch_propagates_enable_fp_fusion_false() -> None:
    launch = _build_program_launch(
        streams=None, device_completion={}, symbol="prog0", segment=[],
        device_channels={}, visited_events=[], warps=4,
        selected={"c0": {"family": "nvfp4_matmul_5d", "parameters": {"enable_fp_fusion": False}}},
        request={"calls": ["c0"]},
        task_owner=None,
        descriptor={"dynamic_argument_indices": [], "platform": "nvidia", "target": "nvidia-sm120"},
        grid=[36, 1, 1], external_writes={}, module=object(), contiguous_gdn=None,
        corex_local=False, corex_single_cta=False,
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

    class SDPA(Module):
        def __init__(self, tokens, heads, width, *, fp8=False, wide_prefix=False):
            self.tokens, self.heads, self.width = tokens, heads, width
            self.fp8, self.wide_prefix = fp8, wide_prefix
            super().__init__(dialect="high", stage="imported", entry="main")

        def forward(self):
            q = self.input("q", tensor_type(DType.BFLOAT16, (self.tokens, self.heads, self.width)))
            kv_type = tensor_type(DType.BFLOAT16, (self.tokens, 1, self.width))
            k, v = (self.input(name, kv_type) for name in ("k", "v"))
            prefix = tuple(self.input(name, kv_type) for name in ("pk", "pv")) if self.wide_prefix else ()
            precision = {"precision": "fp8"} if self.fp8 else {}
            out = F.nn.scaled_dot_product_attention(q, k, v, *prefix, causal=False, **precision)
            self.function("main", (q, k, v, *prefix), (out,))

    comp = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton"))
    m_ord, m_fp8, m_wp = (comp.compile(verify_module(case.build())).module for case in (
        SDPA(128, 8, 256), SDPA(128, 8, 256, fp8=True), SDPA(64, 4, 320, wide_prefix=True),
    ))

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


@pytest.mark.parametrize("long_residual_chain", [False, True])
def test_nvfp4_projection_row_scale_precedes_residual(long_residual_chain: bool) -> None:
    class SharedProjection(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (4, 512)))
            scale = self.input("scale", tensor_type("bfloat16", (4, 1)))
            residual = self.input("residual", tensor_type("bfloat16", (4, 256)))
            weight = _nvfp4_weight(self, "weight", 256, 512, swizzled=True)
            projected = F.math.matmul(x, weight, transpose_b=True)
            scaled = F.math.mul(F.tensors.broadcast_to(scale, shape=(4, 256)), projected)
            result = F.math.add(residual, scaled)
            if long_residual_chain:
                result = F.math.add(residual, result)
            self.function("main", (x, scale, residual), (result,))

    module = SharedProjection(dialect="high_level", stage="distributed", entry="main").build()
    rewritten = form_structured_fused_regions(
        module, hardware=get_target("nvidia-sm120").hardware, supported_kinds={"nvfp4_projection_epilogue"},
    )
    result = rewritten.node_map[rewritten.functions[0].outputs[0]]
    if long_residual_chain:
        assert not any((node.attrs.get("schedule_hint") or {}).get("row_scale") for node in rewritten.nodes)
        return
    assert result.attrs["schedule_hint"]["row_scale"] is True
    assert result.attrs["schedule_hint"]["residual"] is True
    assert result.inputs[-2:] == rewritten.functions[0].parameters[-2:]
    ops = result.attrs["region"].nodes[-4:]
    assert [node.op for node in ops] == ["math.matmul", "tensors.broadcast_to", "math.mul", "math.add"]
    assert ops[2].type == ops[0].type == result.type


@pytest.mark.parametrize("gated, gamma_dtype", [(True, "float32"), (False, "float32"), (False, "bfloat16")])
def test_nvfp4_rms_norm_producer_keeps_quant_and_gate_result_ids(gated: bool, gamma_dtype: str) -> None:
    class Projection(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (4, 2048)))
            gamma = self.input("gamma", tensor_type(gamma_dtype, (2048,)))
            gate_weight = self.input("gate_weight", tensor_type("bfloat16", (1, 2048)))
            weight = _nvfp4_weight(self, "weight", 512, 2048)
            if gamma_dtype == "float32":
                wide = F.nn.rms_norm(F.tensors.cast(x, "float32"), gamma, epsilon=1e-6, weight_bias=1.0)
                norm = F.tensors.cast(wide, "bfloat16")
            else:
                norm = F.nn.rms_norm(x, gamma, epsilon=1e-6, weight_bias=1.0)
            projected = F.math.matmul(norm, weight, transpose_b=True)
            if gated:
                gate = F.math.sigmoid(F.math.matmul(norm, gate_weight, transpose_b=True))
                projected = F.math.mul(projected, F.tensors.broadcast_to(gate, shape=(4, 512)))
            self.function("main", (x, gamma, gate_weight), (projected,))

    metadata = {"speculative_state_abi": 1, BINDING_KEY: {"role": SPECULATIVE_VERIFY_ROLE}}
    hardware = get_target("nvidia-sm120").hardware
    module = Projection(dialect="high_level", stage="distributed", entry="main", metadata=metadata).build()
    module = form_structured_fused_regions(module, hardware=hardware, supported_kinds={"rms_norm_cast"})
    kind = "rms_norm_gate_nvfp4" if gated else "rms_norm_nvfp4"
    rewritten = form_quantized_activation_regions(
        module, hardware, supported_kinds={"quantize_nvfp4", kind}, w4a4_variants=("sm120_nvfp4_mma_w4a4",),
    )
    fused, = (n for n in rewritten.nodes if (n.attrs.get("schedule_hint") or {}).get("fusion_kind") == kind)
    assert fused.attrs["schedule_hint"]["fp32_scale_mul"] is (gamma_dtype == "float32")
    assert fused.attrs["schedule_hint"]["weight_bias"] == 1.0
    assert not any((n.attrs.get("schedule_hint") or {}).get("fusion_kind") == "rms_norm_cast"
                   for n in rewritten.nodes)
    if gated:
        gets = [n for n in rewritten.nodes if n.op == "builtin.get_item" and n.inputs == (fused.id,)]
        assert [n.attrs["index"] for n in gets] == [0, 1]
        old_gate, = (n for n in module.nodes if n.op == "math.sigmoid")
        assert gets[1].id == old_gate.id
    verify_module(rewritten)


@pytest.mark.parametrize("width", [128, 8192])
def test_rms_norm_concat_preserves_function_outputs_and_lowers(tmp_path, width):
    from dataclasses import replace
    from flagmega.artifacts import write_artifact
    from flagmega.compiler import CompileOptions, Compiler

    class TapPack(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (DimVar("tokens", 1, 16), width)))
            tap = self.input("tap", x.type)
            gamma = self.input("gamma", tensor_type("float32", (width,)))
            norm = F.nn.rms_norm(F.tensors.cast(x, "float32"), gamma, epsilon=1e-6)
            pack = F.tensors.concat(tap, x, tap, axis=1)
            self.function("main", (x, tap, gamma), (norm, pack))

    module = TapPack(dialect="high_level", stage="imported", entry="main").build()
    outputs = module.functions[0].outputs
    module = replace(module, nodes=tuple(
        replace(node, metadata={"speculative_hidden_tap": True}) if node.id == outputs[1] else node
        for node in module.nodes
    ))
    hardware = get_target("nvidia-sm120").hardware
    structured = form_structured_fused_regions(module, hardware=hardware, supported_kinds={"rms_norm_cast"})
    fused = form_quantized_activation_regions(structured, hardware, supported_kinds={"rms_norm_concat"})
    assert fused.functions[0].outputs == outputs
    norm, pack = (fused.node_map[key] for key in outputs)
    assert norm.op == pack.op == "builtin.get_item" and norm.inputs == pack.inputs
    assert pack.metadata["speculative_hidden_tap"] is True
    assert not any(node.op == "tensors.concat" for node in fused.nodes)
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(module).module
    assert any(cand.id == "tir.rms_norm.portable_tap_pack"
               for point in compiled.selection_points for cand in point.candidates)
    assert not any(node.op == "tensors.concat" for node in compiled.nodes)
    artifact = write_artifact(compiled, tmp_path / "artifact", target="nvidia-sm120", emit_executable=True)
    source = "\n".join(p.read_text() for p in artifact.rglob("*.py") if p.parent.name != "ir")
    assert ("for rms_reduction_start in" in source) is (width > 4096)
    assert f"tl.arange(0, {width})" in source
