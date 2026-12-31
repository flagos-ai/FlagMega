# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest

from flagmega import ir
from flagmega.compiler import targets
from flagmega.compiler.core.importer.blocks.ffn import encoded_weight
from flagmega.ir import Placement
from flagmega.optimize.gates.generalization import evaluate_generalization_gate


@pytest.mark.parametrize(("preset", "count", "grid"), [
    ("ASCEND_910C_24AIC", 24, (6, 4)),
    ("ASCEND_910B_24AIC", 24, (6, 4)),
    ("ASCEND_910B_20AIC", 20, (4, 4)),
])
def test_ascend_topology_rebinds_target(preset, count, grid):
    original = targets.get_target("ascend-910")
    profile = getattr(targets, preset)
    target = original.with_topology(profile.profile_id)
    assert isinstance(target, targets.Ascend910Target)
    assert (target.codegen_platform, target.codegen_architecture) == ("ascend", "c220")
    assert target.machine.topology == profile
    assert target.capability.cube_core_num == count
    assert target.capability.vector_core_num == 2 * count
    assert targets.Ascend910Capability.from_data(target.capability.to_data()) == target.capability
    assert not target.capability.features
    assert target.options.placements == (Placement((1,), "x", "b"),)
    assert target.machine.distributed_operation_cost_model().physical_sm_count == count
    assert target.tir_selection_policy.workspace_annotator == target.machine.annotate_workspaces
    explicit = Placement(grid, "yx", "bb")
    assert target.with_placement(explicit).with_topology(original.machine.topology).options.placements == (explicit,)


@pytest.mark.parametrize(
    ("tokens", "encoding", "bank_bytes", "explicit_placement", "keep_scalar"),
    [(1, "Q4_0", 144, False, True), (2, "Q4_0", 144, False, False),
     (1, "Q4_0", 144, True, False), (1, "IQ4_XS", 136, False, False)],
)
def test_ascend_scopes_projection_repack_avoidance(tokens, encoding, bank_bytes, explicit_placement, keep_scalar):
    class Graph(ir.Module):
        def forward(self):
            value = self.input("value", ir.tensor_type("float32", (tokens, 256)))
            bank = self.input("bank", ir.tensor_type("uint8", (2, 64, bank_bytes)))
            routes = self.input("routes", ir.tensor_type("int32", (tokens, 1)))
            expert_weight = encoded_weight(bank, dtype=ir.DType.FLOAT32, encoding=encoding)
            projected = ir.F.nn.grouped_matmul(value, expert_weight, routes)
            activated = ir.F.math.silu(projected, name="activation")
            self.function("main", (value, bank, routes), (activated,))

    module = Graph(dialect="high_level", stage="imported", entry="main", metadata={"scope": "text-decoder"}).build()
    target = targets.get_target("ascend-910").with_topology("ascend-910c-24aic")
    if explicit_placement:
        target = target.with_placement(target.options.placements[0])
    assert target.prefer_scalar_vectorization(module.node_map["activation"], module) is keep_scalar


def test_detect_ascend_topology(monkeypatch):
    import torch

    props = SimpleNamespace(major=None, minor=None, cube_core_num=24, vector_core_num=48,
                            L2_cache_size=201_326_592, name="Ascend910_9382")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        is_available=lambda: True, get_device_properties=lambda device: props,
    ), raising=False)
    profile = targets.detect_device_topology(expected_platform="ascend")
    assert profile == targets.ASCEND_910C_24AIC
    assert (profile.l2_cache_bytes, profile.dram_bandwidth_gbps, profile.clock_mhz) == (
        201_326_592, 1555.0, 1600,
    )


def test_generalization_gate_compiles_ascend_topologies():
    result = evaluate_generalization_gate(Path(__file__).resolve().parents[6])
    assert result["ok"], result
    cases = [case for case in result["heterogeneous_compile"]["cases"] if case["target"] == "ascend-910"]
    assert len(cases) == 4
    assert {case["topology"] for case in cases} == {"ascend-910c-24aic", "ascend-910b-20aic"}
    assert all(case["ok"] and case["stage"] == "schedule-kernels" for case in cases)
