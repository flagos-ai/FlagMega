# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Leaf data contracts for e-graph resource-constrained makespan scheduling."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from flagmega.ir import IRModule, Node
from flagmega.ir.schemas.heterogeneous_topology import DeviceEndpoint, HeterogeneousTopology
from flagmega.ir.schemas.program_order import QueueKind


@dataclass(frozen=True)
class ScheduleHardwareBudget:
    """Hardware-agnostic execution queue capacities consumed by e-graph scheduling."""

    compute_units: int = 1
    bandwidth_capacity: int = 100
    copy_engines: int = 1
    collective_engines: int = 1
    cross_stream_sync_us: float = 0.0
    topology: HeterogeneousTopology | None = None

    def __post_init__(self) -> None:
        for name in ("compute_units", "bandwidth_capacity", "copy_engines", "collective_engines"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"ScheduleHardwareBudget.{name} must be a positive int, got {value!r}.")
        if not math.isfinite(self.cross_stream_sync_us) or self.cross_stream_sync_us < 0:
            raise ValueError(
                f"ScheduleHardwareBudget.cross_stream_sync_us must be finite and >= 0, "
                f"got {self.cross_stream_sync_us!r}."
            )
        if self.topology is not None and not isinstance(self.topology, HeterogeneousTopology):
            raise ValueError("ScheduleHardwareBudget.topology must be a HeterogeneousTopology or None.")

    @classmethod
    def from_hardware_model(cls, hardware) -> ScheduleHardwareBudget:
        """Derive queue capacities from a declarative ``HardwareModel`` without vendor branches."""
        compute = getattr(hardware, "compute", None)
        units = getattr(compute, "count", None)
        if units is None:
            units = getattr(compute, "units", None)
        compute_units = units if type(units) is int and units > 0 else 1
        calibration = getattr(hardware, "calibration", None)
        sync_us = float(getattr(calibration, "launch_overhead_us", 0.0) or 0.0)
        return cls(compute_units=compute_units, cross_stream_sync_us=max(0.0, sync_us))

    @classmethod
    def from_topology(cls, topology: HeterogeneousTopology) -> ScheduleHardwareBudget:
        """Build a multi-domain schedule budget from a ``HeterogeneousTopology``."""
        primary = topology.devices[0]
        return cls(
            compute_units=primary.compute_units,
            bandwidth_capacity=primary.bandwidth_capacity,
            copy_engines=primary.copy_engines,
            collective_engines=primary.collective_engines,
            cross_stream_sync_us=primary.cross_stream_sync_us,
            topology=topology,
        )

    def endpoint_for(self, device_domain: str) -> DeviceEndpoint | None:
        return None if self.topology is None else self.topology.device_map.get(device_domain)

    def domain_compute_units(self, device_domain: str) -> int:
        ep = self.endpoint_for(device_domain)
        return self.compute_units if ep is None else ep.compute_units

    def domain_bandwidth_capacity(self, device_domain: str) -> int:
        ep = self.endpoint_for(device_domain)
        return self.bandwidth_capacity if ep is None else ep.bandwidth_capacity

    def domain_copy_engines(self, device_domain: str) -> int:
        ep = self.endpoint_for(device_domain)
        return self.copy_engines if ep is None else ep.copy_engines

    def domain_collective_engines(self, device_domain: str) -> int:
        ep = self.endpoint_for(device_domain)
        return self.collective_engines if ep is None else ep.collective_engines

    def sync_overhead_us(self, src_domain: str, dst_domain: str) -> float:
        if self.topology is not None and src_domain != dst_domain:
            link = self.topology.link_between(src_domain, dst_domain)
            if link is not None:
                return link.latency_us
        ep = self.endpoint_for(dst_domain)
        return self.cross_stream_sync_us if ep is None else ep.cross_stream_sync_us


@dataclass(frozen=True)
class NodeScheduleCost:
    """Temporal duration, device domain, queue lane, and resource footprint for one e-node."""

    duration_us: float
    queue_kind: QueueKind = QueueKind.COMPUTE
    compute_units: int = 0
    bandwidth_pct: int = 0
    device_domain: str = "default"
    src_device_domain: str | None = None
    dst_device_domain: str | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_us) or self.duration_us < 0:
            raise ValueError(f"NodeScheduleCost.duration_us must be finite and >= 0, got {self.duration_us!r}.")
        kind = QueueKind(self.queue_kind)
        if type(self.compute_units) is not int or self.compute_units < 0:
            raise ValueError(f"NodeScheduleCost.compute_units must be >= 0, got {self.compute_units!r}.")
        if type(self.bandwidth_pct) is not int or self.bandwidth_pct < 0:
            raise ValueError(f"NodeScheduleCost.bandwidth_pct must be >= 0, got {self.bandwidth_pct!r}.")
        if (
            not isinstance(self.device_domain, str)
            or not self.device_domain
            or self.device_domain.strip() != self.device_domain
        ):
            raise ValueError("NodeScheduleCost.device_domain must be a non-empty stripped string.")
        object.__setattr__(self, "duration_us", float(self.duration_us))
        object.__setattr__(self, "queue_kind", kind)


NodeScheduleCostFn = Callable[[Node, IRModule], NodeScheduleCost]


__all__ = ["NodeScheduleCost", "NodeScheduleCostFn", "ScheduleHardwareBudget"]
