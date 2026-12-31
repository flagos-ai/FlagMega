# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Colocated regression tests for Q8_1 decode fusion regions and multi-row DP4A weight sharing."""

from __future__ import annotations

import subprocess
import sys

import pytest

from flagmega.compiler.ops.matmul.codegen.triton.quantized.schedule import bind_dp4a_schedule
from flagmega.compiler.core.codegen.triton.layout.lowering_views import _physical_quantized_output_type
from flagmega.compiler.targets.nvidia.sm120.target import NvidiaSm120Target
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.contracts.schedule_tuning import lookup_schedule_rule
from flagmega.ir import DimConst, DType, F, Module, TupleType, emit_module, tensor_type
from flagmega.ir.schemas.states.gdn import GatedDeltaNetStateConfig
from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
from flagmega.ir.types.quantized_type import QuantizedTensorType, quant_encoding


def test_bind_dp4a_schedule_shares_weights_across_multi_row_batches() -> None:
    target = NvidiaSm120Target()
    catalog = target.implementation_catalog()
    impl = catalog.implementation("tir.quantized_matmul.nvidia_dp4a_q8")
    assert impl is not None
    rule = lookup_schedule_rule(
        target.hardware,
        ScheduleProblem("matmul", m=6, n=4096, k=5120, dtype=DType.BFLOAT16,
                        weight_encoding="iq4_xs", activation_encoding="q8_1"),
        variant="nvidia_dp4a_q8",
    )
    assert rule is not None
    _, work_m1, params_m1 = bind_dp4a_schedule(impl, rule, DimConst(1), 4096, 5120, {}, require_full_warps=True)
    _, work_m6, params_m6 = bind_dp4a_schedule(impl, rule, DimConst(6), 4096, 5120, {}, require_full_warps=True)
    assert "static_rows" not in params_m1
    assert params_m6["static_rows"] == 6
    assert work_m6 == work_m1.fixed_value


def test_physical_quantized_output_type_is_encoding_driven_for_any_family() -> None:
    cfg = GatedDeltaNetStateConfig(
        num_layers=1, num_key_heads=2, num_value_heads=4,
        key_head_dim=128, value_head_dim=128, conv_kernel_size=4, hidden_size=512,
    )
    qt = QuantizedTensorType(
        DType.BFLOAT16, (DimConst(1), DimConst(512)), quant_encoding("q8_1"),
    )
    lowered = _physical_quantized_output_type(TupleType((qt, cfg.ref_type)), {"family": "gdn_fused_q8"})
    assert isinstance(lowered, TupleType)
    assert isinstance(lowered.fields[0], TupleType)
    assert len(lowered.fields[0].fields) == 2
    assert lowered.fields[1] == cfg.ref_type


def test_dual_rms_norm_q8_1_compiles_for_sm120(tmp_path) -> None:
    class _DualNormModule(Module):
        def forward(self):
            e = self.input("e", tensor_type(DType.BFLOAT16, (1, 1024)))
            h = self.input("h", tensor_type(DType.BFLOAT16, (1, 1024)))
            we = self.input("we", tensor_type(DType.FLOAT32, (1024,)))
            wh = self.input("wh", tensor_type(DType.FLOAT32, (1024,)))
            w = self.input("w", tensor_type(DType.UINT8, (512, 2048 // 256 * 136)))
            ne = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(e, dtype=DType.FLOAT32), we, epsilon=1e-6), dtype=DType.BFLOAT16)
            nh = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(h, dtype=DType.FLOAT32), wh, epsilon=1e-6), dtype=DType.BFLOAT16)
            cat = F.tensors.concat(ne, nh, axis=-1)
            qw = F.tensors.quantize(
                w, encoding="iq4_xs", native_encoding="IQ4_XS",
                logical_dtype=DType.BFLOAT16, logical_width=2048,
            )
            out = F.math.matmul(cat, qw, transpose_b=True)
            self.function("main", (e, h, we, wh, w), (out,))

    ir_path = tmp_path / "dual_norm.py"
    out_dir = tmp_path / "art"
    emit_module(_DualNormModule(dialect="high", stage="imported", entry="main").build(), ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path), "--target", "nvidia-sm120",
            "--emit-executable", "--output", str(out_dir), "--json",
        ],
        check=True, capture_output=True, text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert "tir.quantize_q8_1.sm120_dual_rms_norm_q8" in final_ir
    assert "tir.concat." not in final_ir


@pytest.mark.parametrize("rows", [1, 4])
def test_gdn_fused_q8_and_gqa_decode_fused_q8_compile_for_sm120(rows: int, tmp_path) -> None:
    gdn_cfg = GatedDeltaNetStateConfig(
        num_layers=1, num_key_heads=2, num_value_heads=4,
        key_head_dim=128, value_head_dim=128, conv_kernel_size=4, hidden_size=512,
    )
    kv_cfg = PagedAttentionStateConfig(
        num_blocks=4, num_layers=1, block_size=256, num_kv_heads=2, head_dim=128,
        cache_dtype=DType.BFLOAT16,
    )

    class _DecodeBlockModule(Module):
        def forward(self):
            x = self.input("x", tensor_type(DType.BFLOAT16, (rows, 512)))
            nw = self.input("nw", tensor_type(DType.FLOAT32, (512,)))
            gdn_s = self.input("gdn_s", gdn_cfg.ref_type)
            kv_s = self.input("kv_s", kv_cfg.ref_type)
            layer_id = self.input("layer_id", tensor_type(DType.INT32, ()))
            w_qkv = self.input("w_qkv", tensor_type(DType.UINT8, (1024, 512 // 256 * 136)))
            w_z = self.input("w_z", tensor_type(DType.UINT8, (512, 512 // 256 * 136)))
            w_b = self.input("w_b", tensor_type(DType.UINT8, (4, 512 // 256 * 136)))
            w_a = self.input("w_a", tensor_type(DType.UINT8, (4, 512 // 256 * 136)))
            w_out = self.input("w_out", tensor_type(DType.UINT8, (512, 512 // 256 * 136)))
            cw = self.input("cw", tensor_type(DType.FLOAT32, (1024, 1, 4)))
            a_log = self.input("a_log", tensor_type(DType.FLOAT32, (4,)))
            dt_bias = self.input("dt_bias", tensor_type(DType.FLOAT32, (4,)))
            gnw = self.input("gnw", tensor_type(DType.FLOAT32, (128,)))
            w_q = self.input("w_q", tensor_type(DType.UINT8, (1024, 512 // 256 * 136)))
            w_k = self.input("w_k", tensor_type(DType.UINT8, (256, 512 // 256 * 136)))
            w_v = self.input("w_v", tensor_type(DType.UINT8, (256, 512 // 256 * 136)))
            w_o = self.input("w_o", tensor_type(DType.UINT8, (512, 512 // 256 * 136)))
            qnw = self.input("qnw", tensor_type(DType.FLOAT32, (128,)))
            knw = self.input("knw", tensor_type(DType.FLOAT32, (128,)))
            rope_t = self.input("rope_t", tensor_type(DType.FLOAT32, (rows, 2, 32)))

            def _q(w):
                return F.tensors.quantize(
                    w, encoding="iq4_xs", native_encoding="IQ4_XS",
                    logical_dtype=DType.BFLOAT16, logical_width=512,
                )

            xn = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(x, dtype=DType.FLOAT32), nw, epsilon=1e-6), dtype=DType.BFLOAT16)
            qkv = F.math.matmul(xn, _q(w_qkv), transpose_b=True)
            conv_t = F.nn.gated_delta_net_convolution(qkv, gdn_s, cw, conv_kernel_size=4)
            c0, c1 = F.tensors.get_items(conv_t, 0, 1)
            z = F.math.matmul(xn, _q(w_z), transpose_b=True)
            b = F.math.matmul(xn, _q(w_b), transpose_b=True, output_data_type=DType.BFLOAT16)
            a = F.math.matmul(xn, _q(w_a), transpose_b=True, output_data_type=DType.BFLOAT16)
            rec_t = F.nn.gated_delta_net(
                c1, c0, z, xn, b, a, a_log, dt_bias, gnw,
                epsilon=1e-6, num_key_heads=2, num_value_heads=4, key_head_dim=128, value_head_dim=128,
                preprojected_gates=True, value_head_order="tiled",
            )
            r0, r1 = F.tensors.get_items(rec_t, 0, 1)
            gdn_y = F.math.add(x, F.math.matmul(r0, _q(w_out), transpose_b=True))

            qn = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(gdn_y, dtype=DType.FLOAT32), nw, epsilon=1e-6), dtype=DType.BFLOAT16)
            q_proj = F.math.matmul(qn, _q(w_q), transpose_b=True)
            q4 = F.tensors.reshape(q_proj, (rows, 4, 2, 128))
            q3 = F.tensors.reshape(F.tensors.slice(q4, starts=(0,), ends=(1,), axes=(2,)), (rows, 4, 128))
            g3 = F.tensors.reshape(F.tensors.slice(q4, starts=(1,), ends=(2,), axes=(2,)), (rows, 4, 128))
            k3 = F.tensors.reshape(F.math.matmul(qn, _q(w_k), transpose_b=True), (rows, 2, 128))
            v3 = F.tensors.reshape(F.math.matmul(qn, _q(w_v), transpose_b=True), (rows, 2, 128))
            q_norm = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(q3, dtype=DType.FLOAT32), qnw, epsilon=1e-6), dtype=DType.BFLOAT16)
            k_norm = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(k3, dtype=DType.FLOAT32), knw, epsilon=1e-6), dtype=DType.BFLOAT16)
            qr = F.nn.rope(q_norm, rope_t, interleaved=False, round_products=False)
            kr = F.nn.rope(k_norm, rope_t, interleaved=False, round_products=False)
            no_adv = F.builtin.scalar_const(tensor_type(DType.BOOL, ()), False)
            ks = F.nn.update_paged_attention_kv_cache(kr, kv_s, layer_id, no_adv, cache_kind="key", layout=("seq", "head", "dim"))
            vs = F.nn.update_paged_attention_kv_cache(v3, ks, layer_id, no_adv, cache_kind="value", layout=("seq", "head", "dim"))
            attn = F.nn.paged_attention(qr, vs, layer_id, scale=128**-0.5, layout=("seq", "head", "dim"), hidden_size=512)
            gated = F.tensors.reshape(F.math.mul(attn, F.math.sigmoid(g3)), (rows, 512))
            out = F.math.add(gdn_y, F.math.matmul(gated, _q(w_o), transpose_b=True))
            self.function(
                "main",
                (x, nw, gdn_s, kv_s, layer_id, w_qkv, w_z, w_b, w_a, w_out, cw, a_log, dt_bias, gnw,
                 w_q, w_k, w_v, w_o, qnw, knw, rope_t),
                (out, r1, vs),
            )

    ir_path = tmp_path / f"decode_block_m{rows}.py"
    out_dir = tmp_path / f"art_m{rows}"
    emit_module(_DecodeBlockModule(dialect="high", stage="imported", entry="main").build(), ir_path)
    proc = subprocess.run(
        [
            sys.executable, "-m", "flagmega", "compile",
            "--input", str(ir_path), "--target", "nvidia-sm120",
            "--emit-executable", "--output", str(out_dir), "--json",
        ],
        check=True, capture_output=True, text=True,
    )
    assert '"ok": true' in proc.stdout
    final_ir = (out_dir / "ir" / "final.py").read_text()
    assert "tir.gdn_fused_q8.sm120_2launch_q8" in final_ir
    assert "tir.gqa_decode_fused.sm120_fused" in final_ir
    assert "tir.gdn_convolution." not in final_ir
    assert "tir.gated_delta_net." not in final_ir
    assert "tir.ragged_paged_attention." not in final_ir
    if rows > 1:
        assert f"'static_rows': {rows}" in final_ir
