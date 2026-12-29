# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

import pytest

from flagmega.errors import IRSchemaError
from flagmega.ir import Placement


@pytest.mark.parametrize("target_name, profile_name, expected_placement, sm_count", [
    ("NvidiaSm90Target", "H800_SXM_132SM", Placement((8, 16), "yx", "bb"), 132),
    ("NvidiaSm90Target", "H20_SXM_78SM", Placement((4, 16), "yx", "bb"), 78),
    ("NvidiaSm120Target", "RTX_5060TI_36SM", Placement((1,), "x", "b"), 36),
    ("NvidiaSm120Target", "RTX_5090_170SM", Placement((1,), "x", "b"), 170),
])
def test_target_uses_profile_for_cost_and_placement(target_name, profile_name, expected_placement, sm_count):
    from flagmega.compiler import targets
    profile = getattr(targets, profile_name)
    target = getattr(targets, target_name)(topology=profile.profile_id)
    assert target.machine.topology == profile
    assert target.options.placements == (expected_placement,)
    cost = target.machine.distributed_operation_cost_model()
    assert cost.physical_sm_count == sm_count
    if sm_count == 132:
        assert cost.identity == "nvidia.h800-target-op-cost/v3"
        assert cost.chip_global_read_bytes_per_cycle == 1908
    assert target.with_placement(Placement((2, 4), "yx", "bb")).machine.topology == profile


@pytest.mark.parametrize("target_name, default_placement, h20_placement", [
    ("NvidiaSm90Target", Placement((8, 16), "yx", "bb"), Placement((4, 16), "yx", "bb")),
    ("NvidiaSm120Target", Placement((1,), "x", "b"), Placement((1,), "x", "b")),
    ("NvidiaSm89Target", Placement((8, 16), "yx", "bb"), Placement((4, 16), "yx", "bb")),
])
def test_topology_preserves_explicit_placement_equal_to_default(target_name, default_placement, h20_placement):
    from flagmega.compiler import targets
    target_cls = getattr(targets, target_name)
    target = target_cls()
    placement = default_placement
    assert target.options.placements == (placement,)
    implicit = target.with_topology("nvidia-h20-sxm")
    assert implicit.options.placements == (h20_placement,)
    assert implicit.with_topology(target.machine.topology).options.placements == (placement,)

    explicit_override = Placement((2, 4), "yx", "bb")
    for explicit in (
        target.with_placement(placement),
        target.with_placement(explicit_override),
        target_cls(options=target.options),
    ):
        expected = explicit.options.placements
        configured = explicit.with_topology("nvidia-h20-sxm")
        assert configured.options.placements == expected
        assert configured.with_topology("nvidia-rtx5090").options.placements == expected


def test_topology_round_trip_and_placement_bound():
    from flagmega.compiler.targets import DeviceTopologyProfile, H800_SXM_132SM, default_cooperative_placement

    assert DeviceTopologyProfile.from_data(H800_SXM_132SM.to_data()) == H800_SXM_132SM
    with pytest.raises(IRSchemaError):
        replace(H800_SXM_132SM, dram_bandwidth_gbps=float("nan"))
    with pytest.raises(IRSchemaError):
        replace(H800_SXM_132SM, sm_count=True)
    for count in range(1, 257):
        topology = replace(H800_SXM_132SM, sm_count=count)
        y, x = default_cooperative_placement(topology).hierarchy
        assert 1 <= y * x <= count


def test_shared_memory_ring_shrinks_on_sm120():
    from flagmega.compiler.targets import NvidiaSm120Target

    machine = NvidiaSm120Target().machine
    matches = [
        impl for impl in machine.triton_implementation_model().implementations
        if impl.family == "dense_matmul" and impl.parameters.get("block_k") == 1024
        and impl.parameters.get("tile_n") == 16 and impl.transfer_pipeline is not None
        and "accumulation_mode" not in impl.parameters
    ]
    assert matches
    for impl in matches:
        assert impl.transfer_pipeline.capacity == impl.parameters["num_stages"] == 2
        ring, = (workspace for workspace in impl.shared_workspaces if workspace.name == "weight_stage")
        assert ring.maximum_nbytes == 65536
        assert sum(workspace.maximum_nbytes for workspace in impl.shared_workspaces) <= machine.capability.max_shared_memory_bytes
    assert any(len(impl.shared_workspaces) == 1 for impl in matches)


@pytest.mark.parametrize(("target_name", "preset"), [
    ("NvidiaSm90Target", "ascend-910b-20aic"),
    ("Ascend910Target", "nvidia-h800-sxm"),
])
def test_topology_rejects_cross_platform_presets(target_name, preset):
    from flagmega.compiler import targets
    target = getattr(targets, target_name)
    with pytest.raises(IRSchemaError, match="does not match"):
        target(topology=preset)
    with pytest.raises(IRSchemaError, match="does not match"):
        target().with_topology(preset)
