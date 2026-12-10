# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Device resources and scheduling costs independent of instruction legality."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from math import inf

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import IRSchemaError
from flagmega.ir import DimConst, Placement
from flagmega.passes.auto_distributed.operation_cost import DistributedOperationCostModel

DEVICE_TOPOLOGY_SCHEMA = "flagmega.device-topology/v1"


@dataclass(frozen=True)
class DeviceTopologyProfile:
    profile_id: str
    sm_count: int
    l2_cache_bytes: int
    dram_bandwidth_gbps: float
    clock_mhz: int
    warpgroup_warps: int = 4
    simt_fma_per_sm_cycle: int = 64
    grid_sync_cycles: int = 2200
    ordinary_launch_cycles: int = 2800

    def __post_init__(self) -> None:
        if not isinstance(self.profile_id, str) or not self.profile_id.strip():
            raise IRSchemaError("Device topology profile_id must be a non-empty string.")
        bandwidth = self.dram_bandwidth_gbps
        if type(bandwidth) not in (int, float) or not 0 < bandwidth < inf:
            raise IRSchemaError("Device topology dram_bandwidth_gbps must be finite and positive.")
        for item in fields(self):
            if item.name in ("profile_id", "dram_bandwidth_gbps"):
                continue
            value = getattr(self, item.name)
            if type(value) is not int or value <= 0:
                raise IRSchemaError(f"Device topology {item.name} must be a positive integer.")

    def to_data(self) -> dict[str, object]:
        return {"schema": DEVICE_TOPOLOGY_SCHEMA, **asdict(self)}

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> DeviceTopologyProfile:
        if (not isinstance(data, Mapping) or data.get("schema") != DEVICE_TOPOLOGY_SCHEMA
                or set(data) != {"schema", *(item.name for item in fields(cls))}):
            raise IRSchemaError("Invalid or unsupported device topology profile.")
        return cls(**{item.name: data[item.name] for item in fields(cls)})


H800_SXM_132SM = DeviceTopologyProfile("nvidia-h800-sxm", 132, 52_428_800, 3352.32, 1755)
H20_SXM_78SM = DeviceTopologyProfile("nvidia-h20-sxm", 78, 62_914_560, 4000.0, 1980)
RTX_4090_128SM = DeviceTopologyProfile("nvidia-rtx4090", 128, 75_497_472, 1008.0, 2520)
RTX_5060TI_36SM = DeviceTopologyProfile("nvidia-rtx5060ti", 36, 33_554_432, 448.0, 2572)
RTX_5090_170SM = DeviceTopologyProfile("nvidia-rtx5090", 170, 100_663_296, 1792.0, 2407)

_PRESETS = {profile.profile_id: profile for profile in (
    H800_SXM_132SM, H20_SXM_78SM, RTX_4090_128SM, RTX_5060TI_36SM, RTX_5090_170SM,
)}


def resolve_device_topology(
    spec_or_profile: DeviceTopologyProfile | str | None,
    *,
    default: DeviceTopologyProfile | str = H800_SXM_132SM,
) -> DeviceTopologyProfile:
    profile = default if spec_or_profile is None else spec_or_profile
    if isinstance(profile, DeviceTopologyProfile):
        return profile
    if isinstance(profile, str) and profile in _PRESETS:
        return _PRESETS[profile]
    raise IRSchemaError(f"Unknown device topology profile {profile!r}.")


def default_cooperative_placement(topology: DeviceTopologyProfile) -> Placement:
    count = topology.sm_count
    if count < 8:
        return Placement((1, count), "yx", "bb")
    # Prefer power-of-two columns with at least four rows, then retain the
    # largest even number of rows that fits on the device.
    x = min(16, 1 << ((count // 4).bit_length() - 1))
    y = (count // x) & ~1
    return Placement((y, x), "yx", "bb")


def cost_model_from_topology(
    topology: DeviceTopologyProfile, *, resident_ctas_per_sm: int = 1,
) -> DistributedOperationCostModel:
    bandwidth = max(1, round(topology.dram_bandwidth_gbps / (topology.clock_mhz * 1e-3)))
    identity = f"topology.{topology.profile_id}/v1"
    if topology == H800_SXM_132SM:
        # Preserve the calibrated cost catalog used by existing checkpoints.
        bandwidth = 1908
        identity = "nvidia.h800-target-op-cost/v3"
    return DistributedOperationCostModel(
        block_local_read_bytes_per_cycle=1024,
        block_local_write_bytes_per_cycle=1024,
        block_local_latency_cycles=20,
        elementwise_elements_per_cycle=128,
        simt_fma_per_cycle=topology.simt_fma_per_sm_cycle,
        chip_global_read_bytes_per_cycle=bandwidth,
        chip_global_write_bytes_per_cycle=bandwidth,
        chip_global_latency_cycles=300,
        block_synchronization_cycles=25,
        grid_synchronization_cycles=topology.grid_sync_cycles,
        physical_sm_count=topology.sm_count,
        resident_ctas_per_sm=resident_ctas_per_sm,
        identity=identity,
    )


def bound_transfer_pipeline_to_shared_memory(
    implementation: TritonImplementation, capability,
) -> TritonImplementation:
    """Reduce resizable rings to the deepest pipeline that can fit in shared memory."""
    pipeline = implementation.transfer_pipeline
    workspaces = implementation.shared_workspaces
    if pipeline is None or pipeline.capacity is None or pipeline.capacity < 3 or not workspaces:
        return implementation
    budget = capability.max_shared_memory_bytes
    total_bytes = sum(workspace.maximum_nbytes for workspace in workspaces)
    if total_bytes <= budget:
        return implementation

    capacity = pipeline.capacity
    is_ring = tuple(bool(workspace.type.shape and workspace.type.shape[0] == DimConst(capacity))
                    for workspace in workspaces)
    ring_bytes = sum(workspace.maximum_nbytes for workspace, ring in zip(workspaces, is_ring) if ring)
    if not ring_bytes:
        return implementation
    fixed_bytes = total_bytes - ring_bytes
    stage_bytes = ring_bytes // capacity
    depth = min(capacity - 1, (budget - fixed_bytes) // stage_bytes)
    logical_stages = implementation.parameters.get("num_stages")
    if (type(logical_stages) is int and 0 < logical_stages < capacity
            and capacity == 1 << (logical_stages - 1).bit_length() and depth >= 2):
        # Keep the storage alignment of catalogs that pad their logical ring
        # depth to a power of two.
        depth = 1 << (depth.bit_length() - 1)
    if depth < 2:
        # Keep the original resource contract for the target's legality checks.
        return implementation

    resized = tuple(
        replace(workspace, type=replace(workspace.type, shape=(DimConst(depth), *workspace.type.shape[1:])))
        if ring else workspace
        for workspace, ring in zip(workspaces, is_ring)
    )
    parameters = dict(implementation.parameters)
    if "num_stages" in parameters or implementation.family == "dense_matmul":
        parameters["num_stages"] = depth
    return replace(implementation, parameters=parameters, shared_workspaces=resized,
                   transfer_pipeline=replace(pipeline, capacity=depth))


__all__ = [
    "DEVICE_TOPOLOGY_SCHEMA",
    "DeviceTopologyProfile",
    "H800_SXM_132SM",
    "H20_SXM_78SM",
    "RTX_4090_128SM",
    "RTX_5060TI_36SM",
    "RTX_5090_170SM",
    "bound_transfer_pipeline_to_shared_memory",
    "cost_model_from_topology",
    "default_cooperative_placement",
    "resolve_device_topology",
]
