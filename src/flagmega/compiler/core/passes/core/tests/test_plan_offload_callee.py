# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for reusable-callee tiered expert-bank offloading."""

from __future__ import annotations

import pytest

from flagmega.compiler.core.passes.core.plan_offload import OffloadOptions, plan_offload
from flagmega.compiler.targets import get_target
from flagmega.ir import F, Module, tensor_type, verify_module
from flagmega.ir.core.graph_walk import function_nodes


def _build_reusable_callee_moe(*, num_layers: int = 3, num_experts: int = 8, top_k: int = 2,
                               hidden: int = 64, inter: int = 32, tokens: int = 4,
                               source_layers: tuple[int, ...] | None = None):
    class _DemoReusableMoE(Module):
        def forward(self):
            x = self.input("x", tensor_type("bfloat16", (tokens, hidden)), id="x")

            def _nvfp4_bank(layer, part, rows, width):
                codes = self.weight(
                    f"l{layer}_{part}_codes", tensor_type("uint8", (num_experts, rows, width // 2)),
                    source="model.safetensors", key=f"l{layer}.{part}.w", id=f"w_l{layer}_{part}_c",
                )
                scales = self.weight(
                    f"l{layer}_{part}_scales", tensor_type("float8_e4m3fn", (num_experts, rows, width // 16)),
                    source="model.safetensors", key=f"l{layer}.{part}.s", id=f"w_l{layer}_{part}_s",
                )
                gscale = self.weight(
                    f"l{layer}_{part}_gs", tensor_type("float32", (num_experts, 1, 1)),
                    source="model.safetensors", key=f"l{layer}.{part}.g", id=f"w_l{layer}_{part}_g",
                )
                return F.tensors.quantize(
                    codes, scales, gscale,
                    encoding="nvfp4", logical_dtype="bfloat16", logical_width=width, scale_block=(1, 16),
                )

            first_banks = tuple(_nvfp4_bank(0, p, r, w) for p, r, w in (
                ("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter),
            ))
            first_router = self.weight(
                "l0_router", tensor_type("bfloat16", (num_experts, hidden)),
                source="model.safetensors", key="l0.router", id="w_l0_router",
            )

            m_in = self.input("mixed", x.type, id="mlp_mixed", metadata={"function_parameter": "mlp_layer"})
            m_rt = self.input("router", first_router.type, id="mlp_router", metadata={"function_parameter": "mlp_layer"})
            m_g = self.input("gate", first_banks[0].type, id="mlp_gate", metadata={"function_parameter": "mlp_layer"})
            m_u = self.input("up", first_banks[1].type, id="mlp_up", metadata={"function_parameter": "mlp_layer"})
            m_d = self.input("down", first_banks[2].type, id="mlp_down", metadata={"function_parameter": "mlp_layer"})
            logits = F.math.matmul(m_in, m_rt, transpose_b=True)
            indices, scores = F.tensors.get_items(F.nn.moe_route(logits, topk=top_k), 0, 1)
            g = F.nn.grouped_matmul(m_in, m_g, indices)
            u = F.nn.grouped_matmul(m_in, m_u, indices)
            d = F.nn.grouped_matmul(F.math.mul(F.math.silu(g), u), m_d, indices)
            out = F.nn.moe_combine(d, scores)
            self.function(
                "mlp_layer", (m_in, m_rt, m_g, m_u, m_d), (out,),
                attrs={"calling_convention": "device", "noinline": True, "reusable": True},
            )

            cur = x
            for layer in range(num_layers):
                if layer == 0:
                    router_w, banks = first_router, first_banks
                else:
                    router_w = self.weight(
                        f"l{layer}_router", tensor_type("bfloat16", (num_experts, hidden)),
                        source="model.safetensors", key=f"l{layer}.router", id=f"w_l{layer}_router",
                    )
                    banks = tuple(_nvfp4_bank(layer, p, r, w) for p, r, w in (
                        ("gate", inter, hidden), ("up", inter, hidden), ("down", hidden, inter),
                    ))
                cur = F.builtin.call(
                    cur, router_w, *banks, callee="mlp_layer", result_type=out.type, name=f"layer_{layer}_mlp",
                    metadata={} if source_layers is None else {"layer_index": source_layers[layer]},
                )
            self.function("main", (x,), (cur,))

    return verify_module(_DemoReusableMoE(dialect="high_level", stage="imported", entry="main").build())


def test_plan_offload_rewrites_reusable_mlp_callee_once() -> None:
    module = _build_reusable_callee_moe(num_layers=3)
    target = get_target("nvidia-sm120")
    offloaded = plan_offload(module, target, OffloadOptions(policy="auto", weight_budget_mib=0))
    verify_module(offloaded)

    assert "tiered_banks" in offloaded.metadata
    assert "expert_bank" in offloaded.metadata
    mlp_fn = offloaded.function_map["mlp_layer"]
    mlp_nodes = function_nodes(offloaded, mlp_fn)
    resolves = [n for n in mlp_nodes if n.op == "mem.bank_resolve"]
    stages = [n for n in mlp_nodes if n.op == "mem.bank_stage_async"]
    waits = [n for n in mlp_nodes if n.op == "mem.bank_wait"]
    assert len(resolves) == 1
    assert resolves[0].attrs["layer_id"] is None
    assert len(resolves[0].inputs) == 4
    assert len(stages) == 1
    assert stages[0].attrs["layer_id"] is None
    assert len(waits) == 3

    entry_calls = [
        n for n in function_nodes(offloaded, offloaded.function_map["main"])
        if n.op == "builtin.call" and n.attrs.get("callee") == "mlp_layer"
    ]
    assert len(entry_calls) == 3
    layer_values = [
        offloaded.node_map[call.inputs[2]].attrs["value"] for call in entry_calls
    ]
    assert layer_values == [0, 1, 2]


@pytest.mark.parametrize("source_layers", [(0, 1), (0, 2)])
def test_plan_offload_preserves_reusable_callee_checkpoint_layers(source_layers) -> None:
    module = _build_reusable_callee_moe(num_layers=2, source_layers=source_layers)
    offloaded = plan_offload(module, get_target("nvidia-sm120"), OffloadOptions(policy="auto", weight_budget_mib=0))
    layout = offloaded.metadata["expert_bank"]["nvfp4"]
    if source_layers == (0, 1):
        assert "source_layers" not in layout
    else:
        assert layout["source_layers"] == source_layers


@pytest.mark.parametrize("tokens", [4, 32])
def test_reusable_mlp_callee_end_to_end_bufferize_and_triton_codegen(tokens: int, tmp_path) -> None:
    import ast

    from flagmega.compiler import Compiler
    from flagmega.compiler.core.codegen.triton import renderer as tr
    from flagmega.compiler.core.options import CompileOptions
    from flagmega.ir import verify_buffer_plan

    module = _build_reusable_callee_moe(
        num_layers=3, num_experts=16, top_k=2, hidden=512, inter=512, tokens=tokens,
    )
    comp = Compiler(CompileOptions(
        target="nvidia-sm120",
        codegen_backend="triton",
        offload_policy="host",
        weight_budget_mib=1,
    ))
    result = comp.compile(module)
    assert result.module.stage == "bufferized_tir"
    plan = verify_buffer_plan(result.module)
    assert len(plan.expert_bank_epochs) == 3

    out = tmp_path / f"tok_{tokens}"
    manifest = tr.render_triton_package(result.module, out)
    for rec in manifest["program_sources"]:
        ast.parse((out / rec["source"]).read_text(encoding="utf-8"))
    assert len(manifest["program_sources"]) < 25
    assert any(fn["function"] == "mlp_layer" for fn in manifest["program_execution"]["functions"])
