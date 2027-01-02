# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.codegen.triton.tests._program_sources import read_program_sources
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight, expert_mlp
from flagmega.compiler.targets.ascend.c220.target import Ascend910Target
from flagmega.compiler.targets.nvidia.sm90.target import NvidiaSm90Target
from tests.compiler_host import compiler_for_target


@pytest.mark.parametrize(("tokens", "dtype"), [(1, "float32"), (2, "float32"), (1, "bfloat16")])
@pytest.mark.parametrize(("encoding", "row_bytes"), [("IQ4_XS", 272), ("Q5_K", 352)])
def test_sm90_routed_expert_regions(tmp_path, tokens, dtype, encoding, row_bytes):
    class RoutedExperts(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type(dtype, (tokens, 2048)))
            ids = self.input("ids", ir.tensor_type("int32", (tokens, 8)))
            scores = self.input("scores", ir.tensor_type("float32", (tokens, 8)))
            gate = self.input("gate", ir.tensor_type("uint8", (9, 512, 1088)))
            up = self.input("up", gate.type)
            down = self.input("down", ir.tensor_type("uint8", (9, 2048, row_bytes)))
            banks = tuple(
                encoded_weight(bank, dtype=ir.DType(dtype), encoding=kind)
                for bank, kind in ((gate, "IQ4_XS"), (up, "IQ4_XS"), (down, encoding))
            )
            result = expert_mlp(value, ids, scores, *banks)
            self.function("main", (value, ids, scores, gate, up, down), (result,))

    imported = RoutedExperts(dialect="high_level", stage="imported", entry="main").build()
    module = compiler_for_target(NvidiaSm90Target()).compile(imported).module
    calls = module.metadata["codegen_package_plan"]["calls"]
    fused = [call["family"] for call in calls if call["family"] in {"routed_bank_gate_up", "routed_bank_down"}]
    if (tokens, dtype) == (1, "float32"):
        assert fused == ["routed_bank_gate_up", "routed_bank_down"]
        package = render_triton_package(module, tmp_path)
        assert len(package["kernels"]) == 2
        assert all(kernel["grid"][0] > 1 for kernel in package["kernels"])
    else:
        assert not fused
        assert sum(call["family"] == "grouped_matmul" for call in calls) == 3


def test_ascend_c220_q4_0_routed_expert_regions(tmp_path):
    class RoutedQ4Experts(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (1, 2048)))
            ids = self.input("ids", ir.tensor_type("int32", (1, 8)))
            scores = self.input("scores", ir.tensor_type("float32", (1, 8)))
            gate = self.weight("gate", ir.tensor_type("uint8", (9, 512, 1152)), source="test.gguf", key="gate")
            up = self.weight("up", ir.tensor_type("uint8", (9, 512, 1152)), source="test.gguf", key="up")
            down = self.weight("down", ir.tensor_type("uint8", (9, 2048, 288)), source="test.gguf", key="down")
            banks = tuple(encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding="Q4_0") for bank in (gate, up, down))
            result = expert_mlp(value, ids, scores, *banks)
            self.function("main", (value, ids, scores), (result,))

    imported = RoutedQ4Experts(dialect="high_level", stage="imported", entry="main").build()
    target = Ascend910Target(topology="ascend-910c-24aic")
    module = compiler_for_target(target).compile(imported).module
    calls = module.metadata["codegen_package_plan"]["calls"]
    assert [(c["family"], c["variant"]) for c in calls] == [
        ("routed_bank_gate_up", "c220_q4_0_planar"),
        ("routed_bank_down", "c220_q4_0_planar"),
    ]
    package = render_triton_package(module, tmp_path)
    assert [kernel["grid"] for kernel in package["kernels"]] == [[96, 1, 1], [16, 1, 1], [128, 1, 1], [16, 1, 1]]
    source = read_program_sources(tmp_path, package)
    assert "routed_q4_0_gate_up_split_k" in source
    assert "routed_q4_0_gate_up_reduce_silu" in source
    assert "routed_q4_0_down_route_partials" in source
    assert "routed_q4_0_down_reduce" in source


def test_moe_route_rejects_fully_masked_row(tmp_path):
    import os
    import subprocess
    import sys
    from textwrap import dedent

    pytest.importorskip("triton")
    pytest.importorskip("torch")
    from flagmega.compiler.core.codegen.triton.templates import KernelTemplateSpec, TritonTemplateRegistry

    registry = TritonTemplateRegistry()
    call = dict(
        family="moe_route", variant="portable", symbol="route_kernel",
        signature="logits_ptr, indices_ptr, weights_ptr",
        logits="logits_ptr + _fm_token * 2 + _fm_expert",
        indices="indices_ptr + _fm_token * 2 + _fm_route",
        weights="weights_ptr + _fm_token * 2 + _fm_route",
        group_count=1, per_group=2, expert_tile=4, route_tile=4,
        topk=2, topk_group=1, group_tile=1, score_fn="softmax",
        bias=None, normalize=True, weight_scale=1.0, group_score="max",
    )
    rendered = registry.render_kernel(
        KernelTemplateSpec("moe_route", "portable", "generic", None),
        {"render_calls": [call], "distributed_entry": False, "dynamic_execution": True,
         "num_warps": 4, "mesh_hierarchy": (1,)},
    ).source
    script = "\n".join([
        "import torch\nimport triton\nimport triton.language as tl\n",
        rendered,
        dedent("""
            logits = torch.tensor([[-float("inf"), -float("inf")], [1.0, 2.0]], dtype=torch.float32)
            indices = torch.full((2, 2), -1, dtype=torch.int32)
            weights = torch.full((2, 2), -1.0, dtype=torch.float32)
            route_kernel[(2,)](logits, indices, weights)
            # Fully masked row emits out-of-range sentinel (per_group=2) and zero weights, not duplicate IDs.
            assert indices[0].tolist() == [2, 2], indices[0].tolist()
            assert weights[0].tolist() == [0.0, 0.0], weights[0].tolist()
            # Valid row selects experts in descending probability order with normalized weights.
            assert indices[1].tolist() == [1, 0], indices[1].tolist()
            probs = torch.softmax(logits[1], dim=0)
            torch.testing.assert_close(weights[1], probs[[1, 0]], rtol=1e-5, atol=1e-5)
        """),
    ])
    path = tmp_path / "moe_route_masked.py"
    path.write_text(script)
    completed = subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True,
    )
    assert completed.returncode == 0, completed.stderr
