# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for nn.conv2d, portable TIR block fusions, hoisted Q8_1, and declarative task domains."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flagmega.compiler import CompileOptions, Compiler
from flagmega.contracts.fusion_policy import FusionRule, FusionTuningTable
from flagmega.compiler.core.rewrite.egraph import EGraphSession
from flagmega.compiler.core.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir import F, Module, get_definition, tensor_type
from flagmega.compiler.ops.fused import egraph_fusion_rules, fusion_node_cost
from flagmega.compiler.targets import get_target


def test_conv2d_evaluator_parity_and_sm120_implicit_gemm_selection():
    assert get_definition("nn.conv2d").standalone_task_domain is True

    class ConvNet(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (16, 16, 32)))
            w = self.input("w", tensor_type("bfloat16", (3, 3, 32, 64)))
            b = self.input("b", tensor_type("bfloat16", (64,)))
            r = self.input("r", tensor_type("bfloat16", (16, 16, 64)))
            c = F.nn.conv2d(x, w, b, padding=(1, 1), stride=(1, 1), name="conv")
            y = F.math.add(c, r, name="conv_res")
            self.function("main", (x, w, b, r), (y,))

    mod = ConvNet(dialect="high_level", stage="imported", entry="main").build()
    torch.manual_seed(0)
    x = torch.randn(16, 16, 32, dtype=torch.bfloat16)
    w = torch.randn(3, 3, 32, 64, dtype=torch.bfloat16)
    b = torch.randn(64, dtype=torch.bfloat16)
    r = torch.randn(16, 16, 64, dtype=torch.bfloat16)
    (got,) = TorchEvaluator(DictWeightResolver({})).run(mod, {"x": x, "w": w, "b": b, "r": r})
    expected = (
        torch.nn.functional.conv2d(
            x.unsqueeze(0).permute(0, 3, 1, 2).float(),
            w.permute(3, 2, 0, 1).float(),
            b.float(),
            padding=1,
            stride=1,
        ).permute(0, 2, 3, 1).squeeze(0).to(torch.bfloat16)
        + r
    )
    torch.testing.assert_close(got, expected, atol=2e-2, rtol=2e-2)

    fused_stage = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(
        mod, stop_after="fuse-regions",
    ).module
    assert any(n.op == "builtin.fused_region" and n.attrs["pattern"] == "conv_epilogue" for n in fused_stage.nodes)
    (fused_got,) = TorchEvaluator(DictWeightResolver({})).run(fused_stage, {"x": x, "w": w, "b": b, "r": r})
    torch.testing.assert_close(fused_got, got, atol=0, rtol=0)

    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod).module
    selected = {s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")}
    assert "tir.conv2d.sm120_implicit_gemm" in selected
    assert "tir.elementwise.add.scalar" not in selected


def test_egraph_models_fused_region_vs_primitives_with_hardware_cost():
    class ConvAdd(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (32, 32, 64)))
            w = self.input("w", tensor_type("bfloat16", (3, 3, 64, 64)))
            b = self.input("b", tensor_type("bfloat16", (64,)))
            r = self.input("r", tensor_type("bfloat16", (32, 32, 64)))
            y = F.math.add(F.nn.conv2d(x, w, b, padding=(1, 1), stride=(1, 1)), r, name="out")
            self.function("main", (x, w, b, r), (y,))

    mod = ConvAdd(dialect="high_level", stage="imported", entry="main").build()
    hw = get_target("nvidia-sm120").hardware

    session = EGraphSession()
    session.construct(mod)
    session.apply_rules(
        "FuseConvEpilogue",
        egraph_fusion_rules(patterns=("conv_epilogue",)),
        cost=fusion_node_cost(hw),
        cost_model="hardware-fusion-cost/v1",
    )
    extracted = session.extract()
    assert any(n.op == "builtin.fused_region" and n.attrs["pattern"] == "conv_epilogue" for n in extracted.nodes)

    forbid = FusionTuningTable(rules=(FusionRule(pattern="conv_epilogue", action="forbid", rationale="test"),))
    session2 = EGraphSession()
    session2.construct(mod)
    session2.apply_rules(
        "FuseConvEpilogueForbid",
        egraph_fusion_rules(patterns=("conv_epilogue",)),
        cost=fusion_node_cost(hw, tuning=forbid),
        cost_model="hardware-fusion-cost/v1",
    )
    unfused = session2.extract()
    assert not any(n.op == "builtin.fused_region" for n in unfused.nodes)


def test_portable_tir_fusions_cast_rms_norm_swiglu_and_gated_residual():
    class FusedPatterns(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 512)))
            w = self.input("w", tensor_type("float32", (512,)))
            # cast(bf16->f32) -> rms_norm(f32, f32) -> cast(f32->bf16)
            x32 = F.tensors.cast(x, "float32", name="x32")
            rn32 = F.nn.rms_norm(x32, w, epsilon=1e-6, name="rn32")
            rn_bf16 = F.tensors.cast(rn32, "bfloat16", name="rn_bf16")

            # Large BF16 RMSNorm + SiLU
            big = self.input("big", tensor_type("bfloat16", (256, 512)))
            bw = self.input("bw", tensor_type("bfloat16", (512,)))
            rn_silu = F.math.silu(F.nn.rms_norm(big, bw, epsilon=1e-6), name="rn_silu")

            # Large SwiGLU from [M, 2H] split
            gu = self.input("gu", tensor_type("bfloat16", (256, 1024)))
            g = F.tensors.slice(gu, starts=(0,), ends=(512,), axes=(1,))
            u = F.tensors.slice(gu, starts=(512,), ends=(1024,), axes=(1,))
            sw = F.math.mul(F.math.silu(g), u, name="swiglu_out")
            self.function("main", (x, w, big, bw, gu), (rn_bf16, rn_silu, sw))

    mod = FusedPatterns(dialect="high_level", stage="imported", entry="main").build()
    fused_stage = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(
        mod, stop_after="fuse-regions",
    ).module
    kinds = {n.attrs["schedule_hint"]["fusion_kind"] for n in fused_stage.nodes if n.op == "builtin.fused_region"}
    assert {"rms_norm_cast", "rms_norm_silu", "swiglu"} <= kinds

    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod).module
    cands = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    assert "tir.elementwise.cast.scalar" not in cands
    assert "tir.swiglu.portable" in cands
    assert "tir.elementwise.silu.scalar" not in cands
    assert cands.count("tir.rms_norm.portable") == 2


def test_lower_q8_1_hoists_shared_quant_fuses_glu_and_selects_two_pass_argmax():
    class Iq4DecodeBlock(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 512)))
            wg_raw = self.weight("wg", tensor_type("uint8", (512, 272)), source="s", key="wg")
            wu_raw = self.weight("wu", tensor_type("uint8", (512, 272)), source="s", key="wu")
            wd_raw = self.weight("wd", tensor_type("uint8", (512, 272)), source="s", key="wd")
            wlm_raw = self.weight("wlm", tensor_type("uint8", (4096, 272)), source="s", key="wlm")

            def qweight(raw):
                return F.tensors.quantize(
                    raw, encoding="iq4_xs", native_encoding="IQ4_XS",
                    logical_dtype="bfloat16", logical_width=512,
                )

            gate = F.math.matmul(x, qweight(wg_raw), transpose_b=True, output_data_type="bfloat16")
            up = F.math.matmul(x, qweight(wu_raw), transpose_b=True, output_data_type="bfloat16")
            glu = F.math.mul(F.math.silu(gate), up, name="glu")
            down = F.math.matmul(glu, qweight(wd_raw), transpose_b=True, output_data_type="bfloat16")
            logits = F.math.matmul(down, qweight(wlm_raw), transpose_b=True, output_data_type="float32")
            tok = F.nn.greedy_sample(logits, name="tok")
            self.function("main", (x,), (logits, tok))

    mod = Iq4DecodeBlock(dialect="high_level", stage="imported", entry="main").build()
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod).module
    cands = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    # Shared Q8_1 hoisted once for (gate, up), once for down, once for lm_head.
    assert cands.count("tir.quantize_q8_1.sm120_dynamic") == 3
    # Paired Gate+Up SwiGLU fused into a single DP4A GLU kernel.
    assert cands.count("tir.quantized_matmul.nvidia_dp4a_q8_glu") == 1
    # down + lm_head use zero-SMEM nvidia_dp4a_q8.
    assert cands.count("tir.quantized_matmul.nvidia_dp4a_q8") == 2
    assert "tir.quantized_matmul.nvidia_dp4a" not in cands
    # Single-owner wide-vocab argmax uses 2-pass SM120 kernel.
    assert "tir.greedy_sample.sm120_two_pass" in cands


def test_declarative_standalone_op_contracts_and_sm120_dynamic_block_placement():
    for op_name in (
        "nn.conv2d", "nn.gated_delta_net", "nn.grouped_matmul",
        "nn.moe_combine", "nn.moe_route", "nn.rope", "nn.scaled_dot_product_attention",
    ):
        assert get_definition(op_name).standalone_task_domain is True
    assert get_definition("nn.rms_norm").ordinary_local_family == "rms_norm"
    assert get_definition("nn.paged_attention").ordinary_local_family == "ragged_paged_attention"
    assert get_definition("nn.gated_delta_net").blocks_ordinary_dense_decode is True
    sm120 = get_target("nvidia-sm120")
    assert all(p.physical_level_size("b") == 1 for p in sm120.options.placements)


def test_partial_rope_evaluator_parity_and_fuse_rotary_blocks():
    from flagmega.compiler.core.importer.blocks.attention import apply_rotary
    from flagmega.compiler.ops.attention.fuse_rope import fuse_rotary_blocks

    class PartialRope(Module):
        def forward(self):
            q = self.input("q", tensor_type("bfloat16", (2, 4, 128)))
            cos = self.input("cos", tensor_type("float32", (2, 64)))
            sin = self.input("sin", tensor_type("float32", (2, 64)))
            out = apply_rotary(q, cos, sin, rotary_dim=64, name="q_rope")
            self.function("main", (q, cos, sin), (out,))

    mod = PartialRope(dialect="high_level", stage="imported", entry="main").build()
    fused = fuse_rotary_blocks(mod)
    assert any(n.op == "nn.rope" for n in fused.nodes)
    torch.manual_seed(0)
    feeds = {
        "q": torch.randn(2, 4, 128, dtype=torch.bfloat16),
        "cos": torch.randn(2, 32, dtype=torch.float32).repeat(1, 2),
        "sin": torch.randn(2, 32, dtype=torch.float32).repeat(1, 2),
    }
    ev = TorchEvaluator(DictWeightResolver({}))
    (ref,) = ev.run(mod, feeds)
    (got,) = ev.run(fused, feeds)
    torch.testing.assert_close(got, ref, atol=1e-3, rtol=1e-3)


def test_rms_norm_q8_fusion_in_iq4_decode_block():
    class NormIq4Block(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (1, 1024)))
            wn = self.input("wn", tensor_type("float32", (1024,)))
            w_raw = self.weight("w", tensor_type("uint8", (1024, 544)), source="s", key="w")
            qw = F.tensors.quantize(
                w_raw, encoding="iq4_xs", native_encoding="IQ4_XS",
                logical_dtype="bfloat16", logical_width=1024,
            )
            h = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(x, "float32"), wn, epsilon=1e-6), "bfloat16")
            y = F.math.matmul(h, qw, transpose_b=True, output_data_type="bfloat16")
            self.function("main", (x, wn), (y,))

    mod = NormIq4Block(dialect="high_level", stage="imported", entry="main").build()
    # Verify RMSNorm+Q8_1 fusion happens in high-level IR at fuse-regions (NOT in TIR).
    fused = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(
        mod, stop_after="fuse-regions",
    ).module
    fused_kinds = [
        (n.attrs.get("schedule_hint") or {}).get("fusion_kind")
        for n in fused.nodes
        if n.op == "builtin.fused_region"
    ]
    assert "rms_norm_q8_1" in fused_kinds
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod).module
    cands = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    assert "tir.quantize_q8_1.sm120_rms_norm_q8" in cands
    assert "tir.rms_norm.portable" not in cands
    assert "tir.quantized_matmul.nvidia_dp4a_q8" in cands


def test_fused_region_ordinary_task_mapping_uses_dynamic_mesh_grid():
    class GatedNormAndSwiglu(Module):
        def forward(self):
            res = self.input("res", tensor_type("bfloat16", (64, 512)))
            branch = self.input("branch", tensor_type("bfloat16", (64, 512)))
            gate = self.input("gate", tensor_type("bfloat16", (1, 512)))
            scale = self.input("scale", tensor_type("bfloat16", (512,)))
            bias = self.input("bias", tensor_type("bfloat16", (512,)))
            gate_up = self.input("gate_up", tensor_type("bfloat16", (64, 1024)))
            updated = F.math.add(res, F.math.mul(branch, F.tensors.broadcast_to(gate, shape=(64, 512))))
            normed = F.nn.layer_norm(updated, scale, bias, axis=-1, epsilon=1e-6)
            combined = F.math.add(updated, normed)
            g = F.tensors.slice(gate_up, starts=(0, 0), ends=(64, 512), axes=(0, 1))
            u = F.tensors.slice(gate_up, starts=(0, 512), ends=(64, 1024), axes=(0, 1))
            sw = F.math.mul(F.math.silu(g), u)
            self.function("main", (res, branch, gate, scale, bias, gate_up), (combined, sw))

    mod = GatedNormAndSwiglu(dialect="high_level", stage="imported", entry="main").build()
    res = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod)
    by_cand = {
        s.candidate_id: s.point_id.removeprefix("tir.")
        for s in res.module.selections
        if s.point_id.startswith("tir.")
    }
    assert "tir.gated_residual_norm.portable" in by_cand
    assert "tir.swiglu.portable" in by_cand
    progs = res.module.metadata.get("codegen_package_plan", {}).get("programs", [])
    by_call = {c: p for p in progs for c in p.get("calls", ())}
    for cand in ("tir.gated_residual_norm.portable", "tir.swiglu.portable"):
        prog = by_call[by_cand[cand]]
        assert prog["execution_mesh"]["kind"] == "dynamic"
        assert tuple(prog["grid"]) == (64, 1, 1)


def test_add_rms_norm_q8_and_swiglu_nvfp4_fuse_in_high_level_ir():
    class AddNormIq4(Module):
        def forward(self):
            r0 = self.input("r0", tensor_type("bfloat16", (1, 1024)))
            r1 = self.input("r1", tensor_type("bfloat16", (1, 1024)))
            wn = self.input("wn", tensor_type("float32", (1024,)))
            w_raw = self.weight("w", tensor_type("uint8", (1024, 544)), source="s", key="w")
            qw = F.tensors.quantize(
                w_raw, encoding="iq4_xs", native_encoding="IQ4_XS",
                logical_dtype="bfloat16", logical_width=1024,
            )
            res = F.math.add(r0, r1)
            h = F.tensors.cast(F.nn.rms_norm(F.tensors.cast(res, "float32"), wn, epsilon=1e-6), "bfloat16")
            y = F.math.matmul(h, qw, transpose_b=True, output_data_type="bfloat16")
            out = F.math.add(res, y)
            self.function("main", (r0, r1, wn), (out,))

    mod = AddNormIq4(dialect="high_level", stage="imported", entry="main").build()
    fused = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(
        mod, stop_after="fuse-regions",
    ).module
    kinds = [
        (n.attrs.get("schedule_hint") or {}).get("fusion_kind")
        for n in fused.nodes
        if n.op == "builtin.fused_region"
    ]
    assert "add_rms_norm_q8_1" in kinds
    compiled = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod).module
    cands = [s.candidate_id for s in compiled.selections if s.point_id.startswith("tir.")]
    assert "tir.quantize_q8_1.sm120_add_rms_norm_q8" in cands
    assert "tir.quantized_matmul.nvidia_dp4a_q8" in cands

    class SwigluNvfp4(Module):
        def forward(self):
            gu = self.input("gu", tensor_type("bfloat16", (512, 2048)))
            w_codes = self.weight("wc", tensor_type("uint8", (512, 512)), source="s", key="wc")
            w_scales = self.weight("ws", tensor_type("uint8", (512, 64)), source="s", key="ws")
            qw = F.tensors.quantize(
                w_codes, w_scales, encoding="nvfp4", logical_dtype="bfloat16",
                logical_width=1024, scale_block=(1, 16), dequant_dtype="bfloat16",
            )
            g = F.tensors.slice(gu, starts=(0, 0), ends=(512, 1024), axes=(0, 1))
            u = F.tensors.slice(gu, starts=(0, 1024), ends=(512, 2048), axes=(0, 1))
            sw = F.math.mul(F.math.silu(g), u)
            y = F.math.matmul(sw, qw, transpose_b=True, output_data_type="bfloat16")
            self.function("main", (gu,), (y,))

    mod2 = SwigluNvfp4(dialect="high_level", stage="imported", entry="main").build()
    fused2 = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(
        mod2, stop_after="fuse-regions",
    ).module
    hints2 = [n.attrs.get("schedule_hint") or {} for n in fused2.nodes if n.op == "builtin.fused_region"]
    assert any(h.get("fusion_kind") == "quantize_nvfp4" and h.get("swiglu") is True for h in hints2)
    compiled2 = Compiler(CompileOptions(target="nvidia-sm120", codegen_backend="triton")).compile(mod2).module
    cands2 = [s.candidate_id for s in compiled2.selections if s.point_id.startswith("tir.")]
    assert "tir.quantize_nvfp4.sm120_dynamic" in cands2
    assert "tir.quantized_matmul.sm120_nvfp4_mma_w4a4" in cands2
    assert "tir.swiglu.portable" not in cands2
