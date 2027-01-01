# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated regression tests for SM120 high-level IR region fusion and schedule selection."""

from __future__ import annotations

import pytest

from flagmega.compiler.ops.recurrent.codegen.triton.select import gdn_prefill_work
from flagmega.compiler.models.qwen4_moe.decoder import hyper_mix_primitives
from flagmega.compiler.ops.fused.fuse_structured_regions import form_structured_fused_regions
from flagmega.ir import DimVar, DType, F, Module, VectorType, tensor_type
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig


def _build_hc8_module(lo: int, hi: int):
    tokens = DimVar("tokens", lo, hi)

    class _HcModule(Module):
        def forward(self):
            streams = self.input("streams", tensor_type(DType.FLOAT32, (tokens, 8192)))
            norm_w = self.input("norm_w", tensor_type(DType.FLOAT32, (8192,)))
            dn_c = self.input("dn_c", tensor_type(DType.UINT8, (260, 8192)))
            dn_s = self.input("dn_s", tensor_type(DType.FLOAT32, (260, 256)))
            up_c = self.input("up_c", tensor_type(DType.UINT8, (8192, 256)))
            up_s = self.input("up_s", tensor_type(DType.FLOAT32, (8192, 8)))
            mixed, inj = hyper_mix_primitives(
                streams,
                norm_w,
                (dn_c, dn_s),
                (up_c, up_s),
                None,
                hc_count=4,
                epsilon=1e-6,
                stream_scale=0.25,
                mix_product_cast_dtype="float32",
                collapsed_dtype="float32",
                injection_scale=2.0,
                name="layer0_hc",
                down_rows=256,
            )
            out = F.math.add(mixed, mixed)
            self.function("main", (streams, norm_w, dn_c, dn_s, up_c, up_s), (out, inj))

    return _HcModule(dialect="high", stage="imported", entry="main").build()


def test_fuse_hc_up_collapse_forms_residual_stream_mix_region() -> None:
    module = _build_hc8_module(1, 16)
    fused = form_structured_fused_regions(module)
    regions = [n for n in fused.nodes if n.op == "builtin.fused_region"]
    assert len(regions) == 1
    region = regions[0]
    assert region.attrs["pattern"] == "residual_stream_mix"
    hint = region.attrs["schedule_hint"]
    assert hint["fusion_kind"] == "hc_norm_down"
    assert hint["has_residual"] is False
    assert hint["has_up_collapse"] is True
    assert hint["hc_count"] == 4
    assert hint["hidden_size"] == 2048
    assert hint["rank"] == 256
    assert hint["stream_scale"] == pytest.approx(0.25)
    assert hint["head_scale"] == pytest.approx(0.25)
    assert hint["head_silu"] is True
    assert hint["has_injection"] is True
    assert not any(n.op == "tensors.slice" for n in fused.nodes)


@pytest.mark.parametrize(
    ("lo", "hi", "expected_down"),
    [
        (1, 16, "tir.hc_norm_down.sm120_hc8_norm_dp4a_m8"),
        (17, 2048, "tir.hc_norm_down.sm120_hc8_norm_int8_mma"),
    ],
)
def test_sm120_hc8_schedule_selection_and_workspaces(
    lo: int, hi: int, expected_down: str, tmp_path,
) -> None:
    import subprocess
    import sys

    from flagmega.ir import emit_module

    module = _build_hc8_module(lo, hi)
    ir_path = tmp_path / "hc.py"
    out_dir = tmp_path / "art"
    emit_module(module, ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path),
            "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti",
            "--placement", "x=1/b",
            "--emit-executable",
            "--output", str(out_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert expected_down in final_ir
    assert "tir.hc_up_collapse." not in final_ir
    assert "'has_up_collapse': True" in final_ir


@pytest.mark.parametrize("activation_dtype", [DType.FLOAT32, DType.BFLOAT16])
def test_gdn_prefill_work_accepts_bf16_and_fp32_conv_state(activation_dtype: DType) -> None:
    tokens = DimVar("tokens", 17, 2048)
    cfg = GatedDeltaNetStateConfig(
        num_layers=1,
        num_key_heads=16,
        num_value_heads=32,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_size=4,
        hidden_size=2048,
        activation_dtype=activation_dtype,
    )

    class _ConvModule(Module):
        def forward(self):
            qkv = self.input("qkv", tensor_type(activation_dtype, (tokens, 8192)))
            state = self.input("state", cfg.ref_type)
            weight = self.input("weight", tensor_type(activation_dtype, (8192, 1, 4)))
            out = F.nn.gated_delta_net_convolution(qkv, state, weight, conv_kernel_size=4)
            y, st = F.tensors.get_items(out, 0, 1)
            self.function("main", (qkv, state, weight), (y, st))

    mod = _ConvModule(dialect="high", stage="imported", entry="main").build()
    conv_node = next(n for n in mod.nodes if n.op == "nn.gdn_convolution")
    assert dict(mod.node_map[conv_node.inputs[1]].type.fields)["convolution"].dtype == VectorType(activation_dtype, (8,))
    assert gdn_prefill_work(conv_node, mod) == (128, 1)


@pytest.mark.parametrize(
    ("lo", "hi", "indexed", "expected_attn"),
    [
        (1, 16, True, "tir.ragged_paged_attention.sm120_gqa_decode"),
        (17, 2048, True, "tir.ragged_paged_attention.sm120_flash"),
        (1, 16, False, "tir.ragged_paged_attention.sm120_gqa_decode_packed"),
        (17, 2048, False, "tir.ragged_paged_attention.sm120_flash_int8_g64"),
    ],
)
def test_sm120_gqa_decode_and_kv_prefill_and_slice_selection(
    lo: int, hi: int, indexed: bool, expected_attn: str, tmp_path,
) -> None:
    import subprocess
    import sys

    from flagmega.ir import emit_module
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig

    tokens = DimVar("tokens", lo, hi)
    kv_cfg = PagedAttentionStateConfig(
        num_blocks=16,
        num_layers=1,
        block_size=256,
        num_kv_heads=2,
        head_dim=256,
        cache_dtype=DType.UINT8,
        kv_quant="int8_g64",
    )

    class _AttnDecodeModule(Module):
        def forward(self):
            qkv = self.input("qkv", tensor_type(DType.BFLOAT16, (tokens, 5120)))
            state_in = self.input("state", kv_cfg.ref_type)
            layer_id = self.input("layer_id", tensor_type(DType.INT32, ()))
            advance = self.input("advance", tensor_type(DType.BOOL, ()))
            indices = (self.input("indices", tensor_type(DType.INT32, (tokens, 2051))),) if indexed else ()
            q_sl = F.tensors.slice(qkv, starts=(0,), ends=(4096,), axes=(1,))
            k_sl = F.tensors.slice(qkv, starts=(4096,), ends=(4608,), axes=(1,))
            v_sl = F.tensors.slice(qkv, starts=(4608,), ends=(5120,), axes=(1,))
            q = F.tensors.reshape(q_sl, (tokens, 16, 256))
            k = F.tensors.reshape(k_sl, (tokens, 2, 256))
            v = F.tensors.reshape(v_sl, (tokens, 2, 256))
            no_adv = F.builtin.scalar_const(tensor_type(DType.BOOL, ()), False)
            state1 = F.nn.update_paged_attention_kv_cache(
                k, state_in, layer_id, no_adv, cache_kind="key", layout=("seq", "head", "dim"),
            )
            state2 = F.nn.update_paged_attention_kv_cache(
                v, state1, layer_id, advance, cache_kind="value", layout=("seq", "head", "dim"),
            )
            out = F.nn.paged_attention(
                q, state2, layer_id, *indices, scale=256**-0.5, layout=("seq", "head", "dim"), hidden_size=4096,
            )
            self.function("main", (qkv, state_in, layer_id, advance, *indices), (out, state2))

    mod = _AttnDecodeModule(dialect="high", stage="imported", entry="main").build()
    ir_path = tmp_path / "attn_decode.py"
    out_dir = tmp_path / "art"
    emit_module(mod, ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path),
            "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti",
            "--placement", "x=1/b",
            "--emit-executable",
            "--output", str(out_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert expected_attn in final_ir
    assert "'task_mapping'" in final_ir
    if lo >= 2:
        assert "tir.update_paged_attention_kv_cache.sm120_prefill" in final_ir


@pytest.mark.parametrize(
    ("lo", "hi", "expected_q6k"),
    [
        (1, 16, "tir.q6_k_swiglu.sm120_q6_k_dp4a"),
        (17, 2048, "tir.q6_k_swiglu.sm120_q6_k_int8_mma"),
    ],
)
def test_sm120_q6_k_swiglu_and_dense_mma_selection(lo: int, hi: int, expected_q6k: str, tmp_path) -> None:
    import subprocess
    import sys

    from flagmega.ir import emit_module

    tokens = DimVar("tokens", lo, hi)

    class _SharedExpertModule(Module):
        def forward(self):
            x = self.input("x", tensor_type(DType.FLOAT32, (tokens, 2048)))
            w_q6 = self.input("w_q6", tensor_type(DType.UINT8, (1024, 2048 // 256 * 210)))
            q_w = F.tensors.quantize(
                w_q6, encoding="q6_k", native_encoding="Q6_K",
                logical_dtype=DType.FLOAT32, logical_width=2048,
            )
            mm = F.math.matmul(x, q_w, transpose_b=True)
            g = F.tensors.slice(mm, starts=(0,), ends=(512,), axes=(1,))
            u = F.tensors.slice(mm, starts=(512,), ends=(1024,), axes=(1,))
            act = F.math.mul(F.math.silu(g), u)
            w_router = self.input("w_router", tensor_type(DType.FLOAT32, (256, 2048)))
            logits = F.math.matmul(x, w_router, transpose_b=True)
            self.function("main", (x, w_q6, w_router), (act, logits))

    mod = _SharedExpertModule(dialect="high", stage="imported", entry="main").build()
    ir_path = tmp_path / "shared_expert.py"
    out_dir = tmp_path / "art"
    emit_module(mod, ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path),
            "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti",
            "--placement", "x=1/b",
            "--emit-executable",
            "--output", str(out_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert expected_q6k in final_ir
    if lo >= 17:
        assert "tir.dense_matmul.sm120_mma" in final_ir
    else:
        assert "tir.dense_matmul.sm120_router_warp_fma" in final_ir


@pytest.mark.parametrize(
    ("lo", "hi", "expected_split"),
    [
        (1, 16, "tir.q6_k_split.sm120_q6_k_dp4a"),
        (17, 2048, "tir.q6_k_split.sm120_q6_k_int8_mma"),
    ],
)
def test_sm120_q6_k_split_selection(lo: int, hi: int, expected_split: str, tmp_path) -> None:
    import subprocess
    import sys

    from flagmega.ir import emit_module

    tokens = DimVar("tokens", lo, hi)

    class _Q6KSplitModule(Module):
        def forward(self):
            x = self.input("x", tensor_type(DType.FLOAT32, (tokens, 2048)))
            w2 = self.input("w2", tensor_type(DType.UINT8, (12288, 2048 // 256 * 210)))
            qw2 = F.tensors.quantize(
                w2, encoding="q6_k", native_encoding="Q6_K",
                logical_dtype=DType.FLOAT32, logical_width=2048,
            )
            mm2 = F.math.matmul(x, qw2, transpose_b=True)
            qkv = F.tensors.slice(mm2, starts=(0,), ends=(8192,), axes=(-1,))
            z = F.tensors.slice(mm2, starts=(8192,), ends=(None,), axes=(-1,))
            w4 = self.input("w4", tensor_type(DType.UINT8, (8256, 2048 // 256 * 210)))
            qw4 = F.tensors.quantize(
                w4, encoding="q6_k", native_encoding="Q6_K",
                logical_dtype=DType.FLOAT32, logical_width=2048,
            )
            mm4 = F.math.matmul(x, qw4, transpose_b=True)
            q = F.tensors.slice(mm4, starts=(0,), ends=(4096,), axes=(-1,))
            g = F.tensors.slice(mm4, starts=(4096,), ends=(8192,), axes=(-1,))
            k = F.tensors.slice(mm4, starts=(8192,), ends=(8224,), axes=(-1,))
            v = F.tensors.slice(mm4, starts=(8224,), ends=(8256,), axes=(-1,))
            self.function("main", (x, w2, w4), (qkv, z, q, g, k, v))

    mod = _Q6KSplitModule(dialect="high", stage="imported", entry="main").build()
    ir_path = tmp_path / "q6k_split.py"
    out_dir = tmp_path / "art"
    emit_module(mod, ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path),
            "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti",
            "--placement", "x=1/b",
            "--emit-executable",
            "--output", str(out_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert expected_split in final_ir
    assert "tir.slice." not in final_ir


def test_partial_rotary_fuse_norm_rope_compiles_for_qsa(tmp_path) -> None:
    import subprocess
    import sys

    from flagmega.ir import emit_module

    tokens = DimVar("tokens", 1, 16)

    class _PartialNormRopeModule(Module):
        def forward(self):
            q = self.input("q", tensor_type(DType.BFLOAT16, (tokens, 16, 256)))
            w = self.input("w", tensor_type(DType.FLOAT32, (256,)))
            tbl = self.input("tbl", tensor_type(DType.FLOAT32, (tokens, 2, 32)))
            normed = F.nn.rms_norm(q, w, epsilon=1e-6, weight_bias=1.0)
            rotated = F.nn.rope(normed, tbl, interleaved=False, round_products=False)
            self.function("main", (q, w, tbl), (rotated,))

    mod = _PartialNormRopeModule(dialect="high", stage="imported", entry="main").build()
    ir_path = tmp_path / "partial_norm_rope.py"
    out_dir = tmp_path / "art"
    emit_module(mod, ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path),
            "--target", "nvidia-sm120",
            "--topology", "nvidia-rtx5060ti",
            "--placement", "x=1/b",
            "--emit-executable",
            "--output", str(out_dir),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert "tir.norm_rope.portable" in final_ir
    assert "tir.rms_norm." not in final_ir
    assert "tir.rope." not in final_ir



def test_fuse_scaled_swiglu_into_nvfp4_activation_quantization(tmp_path):
    import subprocess
    import sys

    from flagmega.ir import emit_module

    rows = DimVar("tokens", 1, 16)

    class ScaledSharedProjection(Module):
        def forward(self):
            projected = self.input("projected", tensor_type("float32", (rows, 1024)))
            scale = self.input("scale", tensor_type("float32", (1024,)))
            w = self.input("w", tensor_type("uint8", (2048, 256)))
            ws = self.input("ws", tensor_type("uint8", (2048, 32)))
            wg = self.input("wg", tensor_type("float32", (1, 1)))
            scaled = F.tensors.cast(
                F.math.mul(projected, F.tensors.broadcast_to(scale, shape=(rows, 1024))), "bfloat16",
            )
            gate = F.tensors.slice(scaled, starts=(0,), ends=(512,), axes=(1,))
            up = F.tensors.slice(scaled, starts=(512,), ends=(None,), axes=(1,))
            x = F.math.mul(F.math.silu(gate), up, name="scaled_activation")
            weight = F.tensors.quantize(w, ws, wg, encoding="nvfp4", logical_dtype="bfloat16", logical_width=512,
                                        scale_block=(1, 16))
            result = F.math.matmul(x, weight, transpose_b=True)
            self.function("main", (projected, scale, w, ws, wg), (result,))

    imported, output = tmp_path / "input.py", tmp_path / "artifact"
    emit_module(ScaledSharedProjection(dialect="high_level", stage="imported", entry="main").build(), imported)
    subprocess.run(
        [sys.executable, "-m", "flagmega", "compile", "--input", str(imported), "--target", "nvidia-sm120",
         "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b", "--emit-executable", "--output", str(output),
         "--json"],
        check=True, capture_output=True, text=True,
    )
    final = (output / "ir" / "final.py").read_text()
    assert "'scaled_swiglu': True" in final
    assert "kernel_broadcast_to" not in final
    assert "kernel_elementwise_mul" not in final


def test_sm120_decode_norm_and_residual_projection_fusions(tmp_path):
    import subprocess
    import sys

    from flagmega.compiler.core.importer.blocks.norm import wide_rms_norm
    from flagmega.ir import emit_module

    tokens = DimVar("tokens", 1, 16)

    class _ProjectionModule(Module):
        def forward(self):
            hidden = self.input("hidden", tensor_type(DType.BFLOAT16, (tokens, 2048)))
            gamma = self.input("gamma", tensor_type(DType.FLOAT32, (2048,)))
            dense = self.input("dense", tensor_type(DType.BFLOAT16, (256, 2048)))
            packed = self.input("packed", tensor_type(DType.UINT8, (2048, 2048 // 256 * 210)))
            weight = F.tensors.quantize(
                packed, encoding="q6_k", native_encoding="Q6_K", logical_dtype=DType.BFLOAT16, logical_width=2048,
            )
            normalized = wide_rms_norm(hidden, gamma, 1e-6, name="router_norm", add_one=False)
            logits = F.math.matmul(normalized, dense, transpose_b=True, output_data_type=DType.FLOAT32)
            routes = F.nn.moe_route(logits, topk=8)
            residual_input = F.math.add(normalized, hidden)
            projection = F.math.matmul(hidden, weight, transpose_b=True)
            residual = F.math.add(projection, residual_input)
            self.function("main", (hidden, gamma, dense, packed), (routes, residual))

    source = tmp_path / "projection.py"
    out = tmp_path / "artifact"
    emit_module(_ProjectionModule(dialect="high", stage="imported", entry="main").build(), source)
    command = [
        sys.executable, "-m", "flagmega", "compile", "--input", str(source),
        "--target", "nvidia-sm120", "--topology", "nvidia-rtx5060ti", "--placement", "x=1/b",
        "--emit-executable", "--output", str(out), "--json",
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    ir = (out / "ir" / "final.py").read_text()
    assert "tir.norm_router.sm120_warp_fma" in ir
    assert "tir.q6_k_residual.sm120_q6_k_dp4a" in ir
