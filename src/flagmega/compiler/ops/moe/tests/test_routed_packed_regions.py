# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import pytest

from flagmega import ir
from flagmega.compiler.core.codegen.triton import render_triton_package
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight, expert_mlp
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
