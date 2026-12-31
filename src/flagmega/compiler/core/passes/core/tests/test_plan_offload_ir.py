# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for mem.bank_* IR ops, TieredWeightBankLayout, and plan_offload pass."""

from __future__ import annotations
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources

import json

import pytest

from flagmega.ir import F, Module, QuantizedTensorType, tensor_type, verify_module
from flagmega.ir.bufferization.memory_pool import NVFP4ExpertLayout, TieredWeightBankLayout
from flagmega.ir.core.node import PURE
from flagmega.compiler.core.options import CompileOptions
from flagmega.compiler.core.passes.core.plan_offload import OffloadOptions, plan_offload
from flagmega.compiler.targets import get_target


def _build_moe_module(*, num_layers: int = 2, num_experts: int = 8, top_k: int = 2,
                      hidden: int = 64, inter: int = 32, quantized: bool = False):
    class _DemoMoE(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (4, hidden)), id="x")
            cur = x
            for layer in range(num_layers):
                router_w = self.weight(
                    f"l{layer}_router", tensor_type("bfloat16", (num_experts, hidden)),
                    source="model.safetensors", key=f"l{layer}.router", id=f"w_l{layer}_router",
                )
                logits = F.math.matmul(cur, router_w, transpose_b=True)
                indices, scores = F.tensors.get_items(F.nn.moe_route(logits, topk=top_k), 0, 1)
                if quantized:
                    def _nvfp4_bank(part, rows, width, layer_idx=layer):
                        codes = self.weight(
                            f"l{layer_idx}_{part}_codes", tensor_type("uint8", (num_experts, rows, width // 2)),
                            source="model.safetensors", key=f"l{layer_idx}.{part}.w", id=f"w_l{layer_idx}_{part}_c",
                        )
                        scales = self.weight(
                            f"l{layer_idx}_{part}_scales", tensor_type("float8_e4m3fn", (num_experts, rows, width // 16)),
                            source="model.safetensors", key=f"l{layer_idx}.{part}.s", id=f"w_l{layer_idx}_{part}_s",
                        )
                        gscale = self.weight(
                            f"l{layer_idx}_{part}_gs", tensor_type("float32", (num_experts, 1, 1)),
                            source="model.safetensors", key=f"l{layer_idx}.{part}.g", id=f"w_l{layer_idx}_{part}_g",
                        )
                        return F.tensors.quantize(
                            codes, scales, gscale,
                            encoding="nvfp4", logical_dtype="bfloat16", logical_width=width, scale_block=(1, 16),
                        )

                    w_gate = _nvfp4_bank("gate", inter, hidden)
                    w_up = _nvfp4_bank("up", inter, hidden)
                    w_down = _nvfp4_bank("down", hidden, inter)
                else:
                    w_gate = self.weight(
                        f"l{layer}_gate", tensor_type("bfloat16", (num_experts, inter, hidden)),
                        source="model.safetensors", key=f"l{layer}.gate", id=f"w_l{layer}_gate",
                    )
                    w_up = self.weight(
                        f"l{layer}_up", tensor_type("bfloat16", (num_experts, inter, hidden)),
                        source="model.safetensors", key=f"l{layer}.up", id=f"w_l{layer}_up",
                    )
                    w_down = self.weight(
                        f"l{layer}_down", tensor_type("bfloat16", (num_experts, hidden, inter)),
                        source="model.safetensors", key=f"l{layer}.down", id=f"w_l{layer}_down",
                    )
                g = F.nn.grouped_matmul(cur, w_gate, indices)
                u = F.nn.grouped_matmul(cur, w_up, indices)
                mid = F.math.mul(F.math.silu(g), u)
                d = F.nn.grouped_matmul(mid, w_down, indices)
                cur = F.nn.moe_combine(d, scores)
            self.function("main", (x,), (cur,))

    return verify_module(_DemoMoE(dialect="high_level", stage="imported", entry="main").build())


def test_tiered_weight_bank_layout_matches_nvfp4_and_supports_generic_encodings():
    nv = NVFP4ExpertLayout(4, 16, 2, 128, 64, resident_count=8)
    generic_nv = TieredWeightBankLayout(
        bank_id="experts", num_layers=4, num_experts=16, top_k=2,
        component_shapes=((64, 128), (64, 128), (128, 64)),
        logical_dtype="bfloat16", encoding="nvfp4", resident_count=8,
    )
    assert generic_nv.slot_bytes == nv.slot_bytes
    assert generic_nv.expert_bytes == nv.expert_bytes
    assert generic_nv.resident_bytes == nv.total_resident_count * nv.slot_bytes

    generic_bf16 = TieredWeightBankLayout(
        bank_id="experts", num_layers=2, num_experts=8, top_k=2,
        component_shapes=((32, 64), (32, 64), (64, 32)),
        logical_dtype="bfloat16", encoding=None, resident_count=4,
    )
    assert generic_bf16.slot_bytes % 4096 == 0
    assert generic_bf16.resident_bytes == 8 * generic_bf16.slot_bytes
    assert generic_bf16.cold_bytes == 8 * generic_bf16.slot_bytes


def test_mem_bank_ops_build_and_verify():
    class _MemOps(Module):
        def forward(self):
            offsets = self.input("expert_offsets", tensor_type("int64", (1, 8, 2)), id="expert_offsets")
            layer_desc = self.input("layer_desc", tensor_type("int64", (1, 18)), id="layer_desc")
            cold = self.input("cold_mapped_base", tensor_type("uint8", (4096,)), id="cold_mapped_base")
            resident = self.input("resident_base", tensor_type("uint8", (4096,)), id="resident_base")
            ids = self.input("ids", tensor_type("int32", (4, 2)), id="ids")
            x = self.input("x", tensor_type("bfloat16", (4, 64)), id="x")

            resolved = F.mem.bank_resolve(
                offsets, ids, layer_desc, layer_id=0, num_experts=8, top_k=2, cache_enabled=True,
            )
            slots, miss = F.tensors.get_items(resolved, 0, 1)
            stage = F.mem.bank_stage_async(cold, miss, layer_id=0, stage_bytes=8192, mode="async_copy_stream")
            w = F.mem.bank_wait(
                stage, slots, resident, cold,
                logical_shape=(8, 32, 64), logical_dtype="bfloat16", encoding="nvfp4", component=0, layer_id=0,
            )
            y = F.nn.grouped_matmul(x, w, ids)
            self.function("main", (offsets, layer_desc, cold, resident, ids, x), (y,))

    module = verify_module(_MemOps(dialect="high_level", stage="imported", entry="main").build())
    resolve_node = next(n for n in module.nodes if n.op == "mem.bank_resolve")
    assert resolve_node.effect != PURE and resolve_node.effect.resource == "bank_cache"
    wait_node = next(n for n in module.nodes if n.op == "mem.bank_wait")
    assert isinstance(wait_node.type, QuantizedTensorType)
    assert wait_node.type.layout.kind == "planar_expert"


def test_plan_offload_noop_when_disabled_or_within_budget():
    module = _build_moe_module(quantized=False)
    target = get_target("nvidia-sm120")

    assert plan_offload(module, target, None) == module
    assert plan_offload(module, target, OffloadOptions(policy="none")) == module
    # Tiny module fits easily in a 1024 MiB budget under policy="auto".
    assert plan_offload(module, target, OffloadOptions(policy="auto", weight_budget_mib=1024)) == module


def test_plan_offload_rewrites_bf16_and_nvfp4_moe_and_prunes_expert_weights(tmp_path):
    target = get_target("nvidia-sm120")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps([[10, 9, 8, 7, 1, 2, 3, 4], [1, 2, 3, 4, 10, 9, 8, 7]]))

    # 1) Generic BF16 MoE offloaded via --offload host
    bf16_mod = _build_moe_module(quantized=False)
    rewritten_bf16 = plan_offload(
        bf16_mod, target, OffloadOptions(policy="host", weight_budget_mib=1, expert_profile=profile_path),
    )
    assert "tiered_banks" in rewritten_bf16.metadata
    assert "expert_bank" not in rewritten_bf16.metadata  # Non-NVFP4 stays in generic tiered_banks
    ops = [n.op for n in rewritten_bf16.nodes]
    assert ops.count("mem.bank_resolve") == 2
    assert ops.count("mem.bank_stage_async") == 2
    assert ops.count("mem.bank_wait") == 6
    assert ops.count("nn.grouped_matmul") == 6
    # All old expert weights pruned; only the 2 router weights remain.
    remaining_const_keys = {n.attrs["key"] for n in rewritten_bf16.nodes if n.op == "builtin.weight"}
    assert remaining_const_keys == {"l0.router", "l1.router"}

    # 2) NVFP4 MoE offloaded with dynamic cache slots produces compatible expert_bank + victims
    nv_mod = _build_moe_module(quantized=True)
    rewritten_nv = plan_offload(
        nv_mod, target, OffloadOptions(
            policy="host", weight_budget_mib=1, expert_profile=profile_path, dynamic_expert_slots=2,
        ),
    )
    assert "tiered_banks" in rewritten_nv.metadata
    assert "expert_bank" in rewritten_nv.metadata
    assert rewritten_nv.metadata["nvfp4_dynamic_slots"] == 2
    assert len(rewritten_nv.metadata["nvfp4_cache_victims"]) == 2
    remaining_nv_keys = {n.attrs["key"] for n in rewritten_nv.nodes if n.op == "builtin.weight"}
    assert remaining_nv_keys == {"l0.router", "l1.router"}
    for n in rewritten_nv.nodes:
        if n.op == "mem.bank_resolve":
            assert n.attrs["cache_enabled"] is True
            assert n.effect.resource == "bank_cache"


def test_compile_options_validates_offload_fields():
    opts = CompileOptions(offload_policy="auto", weight_budget_mib=14650, dynamic_expert_slots=64)
    assert opts.offload_policy == "auto"
    with pytest.raises(ValueError):
        CompileOptions(offload_policy="invalid")
    with pytest.raises(ValueError):
        CompileOptions(weight_budget_mib=0)
    with pytest.raises(ValueError):
        CompileOptions(dynamic_expert_slots=300)


@pytest.mark.parametrize("quantized", [False, True])
def test_end_to_end_offloaded_moe_compile_and_triton_codegen(quantized, tmp_path):
    import ast

    from flagmega.compiler.core.codegen.triton import renderer as tr
    from flagmega.compiler import Compiler

    mod = _build_moe_module(quantized=quantized)
    opts = CompileOptions(target="nvidia-sm120", codegen_backend="triton", offload_policy="host", weight_budget_mib=1)
    comp = Compiler(opts)
    result = comp.compile(mod)
    assert result.module.stage == "bufferized_tir"
    assert "tiered_banks" in result.module.metadata
    assert ("expert_bank" in result.module.metadata) is quantized

    out = tmp_path / ("nvfp4" if quantized else "bf16")
    tr.render_triton_package(result.module, out)
    src = read_program_sources(out)
    ast.parse(src)
    assert "bank_resolve" in src
    assert "bank_stage_async" in src
    assert "grouped_matmul" in src
    if quantized:
        from flagmega.ir import verify_buffer_plan

        plan = verify_buffer_plan(result.module)
        assert len(plan.expert_bank_epochs) == 2
        assert ("nvfp4_grouped_" in src) or (".to(tl.float8e4nv, bitcast=True)" in src)
        assert "pointer_type(tl.float8e4nv)" not in src


def test_plan_offload_idempotent_across_bucket_reentry():
    from flagmega.compiler.targets import get_target

    mod = _build_moe_module(quantized=True)
    target = get_target("nvidia-sm120")
    opts = OffloadOptions(policy="host", weight_budget_mib=1)
    first = plan_offload(mod, target, opts)
    second = plan_offload(first, target, opts)
    assert first.metadata["expert_bank"] == second.metadata["expert_bank"]
    assert first.metadata["tiered_banks"] == second.metadata["tiered_banks"]


def test_elementwise_template_avoids_nonexistent_tl_sign():
    from pathlib import Path

    template = (
        Path(__file__).resolve().parents[7]
        / "src/flagmega/compiler/ops/elementwise/codegen/triton/templates/_synthesized/elementwise.py.jinja"
    ).read_text()
    assert "tl.sign(" not in template
