# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Declarative analytical schedule-cost estimators for single-target and heterogeneous topologies."""

from __future__ import annotations

from flagmega.compiler.core.rewrite.egraph.schedule_types import (
    NodeScheduleCost,
    NodeScheduleCostFn,
    ScheduleHardwareBudget,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node, get_definition, logical_type, type_device_domain
from flagmega.ir.schemas.heterogeneous_topology import HeterogeneousTopology
from flagmega.ir.schemas.program_order import QueueKind
from flagmega.ir.types import QuantizedTensorType

_ZERO_COST_OPS = frozenset({"ir.var", "ir.weight", "ir.const", "builtin.var", "builtin.weight", "builtin.const"})


def _tensor_nbytes(value_type) -> int:
    if isinstance(value_type, QuantizedTensorType):
        elements = 1
        for dim in value_type.shape:
            bound = dim.fixed_value if dim.is_fixed else (dim.maximum or dim.minimum or 1)
            elements *= max(1, int(bound))
        blocks = max(1, (elements + value_type.encoding.block_elements - 1) // value_type.encoding.block_elements)
        return blocks * value_type.encoding.block_bytes
    tensor = logical_type(value_type)
    shape = getattr(tensor, "shape", None)
    dtype = getattr(tensor, "dtype", None)
    if shape is None or dtype is None:
        return 0
    elements = 1
    for dim in shape:
        bound = dim.fixed_value if dim.is_fixed else (dim.maximum or dim.minimum or 1)
        elements *= max(1, int(bound))
    return elements * max(1, int(getattr(dtype, "itemsize", 4)))


def queue_kind_for_op(op_name: str) -> QueueKind:
    """Resolve an op's hardware queue strictly from its declarative OpDefinition contract."""
    try:
        definition = get_definition(op_name)
    except KeyError:
        return QueueKind.COMPUTE
    raw = getattr(definition, "execution_queue_kind", "compute")
    return QueueKind(raw)


def default_hardware_schedule_cost(hardware) -> NodeScheduleCostFn:
    """Build a generic analytical ``NodeScheduleCostFn`` from ``HardwareModel`` rates."""
    budget = ScheduleHardwareBudget.from_hardware_model(hardware)
    memories = getattr(hardware, "memory_tiers", None) or getattr(hardware, "memories", ()) or ()
    bws = [
        float(bw)
        for m in memories
        if (bw := getattr(m, "bandwidth_gbps", None) or getattr(m, "bandwidth_gb_s", None)) is not None and bw > 0
    ]
    dram_gb_s = max(bws, default=500.0)
    host_gb_s = min(bws, default=32.0)
    launch_us = budget.cross_stream_sync_us

    def _estimate(node: Node, module: IRModule) -> NodeScheduleCost:
        domain = type_device_domain(node.type) or "default"
        if node.op in _ZERO_COST_OPS:
            return NodeScheduleCost(0.0, QueueKind.COMPUTE, compute_units=0, bandwidth_pct=0, device_domain=domain)
        kind = queue_kind_for_op(node.op)
        in_bytes = sum(
            _tensor_nbytes(module.node_map[inp].type)
            for inp in node.inputs
            if inp in module.node_map
        )
        out_bytes = _tensor_nbytes(node.type)
        total_bytes = max(1, in_bytes + out_bytes)
        if kind is QueueKind.COPY:
            src_domain = (
                type_device_domain(module.node_map[node.inputs[0]].type)
                if node.inputs and node.inputs[0] in module.node_map
                else None
            )
            dur_us = launch_us + max(1, out_bytes) / (host_gb_s * 1e3)
            return NodeScheduleCost(
                dur_us,
                QueueKind.COPY,
                compute_units=0,
                bandwidth_pct=0,
                device_domain=domain,
                src_device_domain=src_domain,
                dst_device_domain=domain,
            )
        if kind is QueueKind.COLLECTIVE:
            dur_us = launch_us + total_bytes / (dram_gb_s * 1e3)
            return NodeScheduleCost(
                dur_us, QueueKind.COLLECTIVE, compute_units=0, bandwidth_pct=0, device_domain=domain,
            )
        dur_us = launch_us + total_bytes / (dram_gb_s * 1e3)
        return NodeScheduleCost(
            dur_us,
            QueueKind.COMPUTE,
            compute_units=budget.compute_units,
            bandwidth_pct=50,
            device_domain=domain,
        )

    return _estimate


def default_topology_schedule_cost(
    topology: HeterogeneousTopology,
    *,
    domain_bandwidth_gbps: dict[str, float] | None = None,
) -> NodeScheduleCostFn:
    """Build a strict multi-domain analytical ``NodeScheduleCostFn`` from ``HeterogeneousTopology``."""
    endpoints = topology.device_map
    bw_table = domain_bandwidth_gbps or {}

    def _resolve_endpoint(domain: str | None, node_id: str):
        if domain is None:
            if len(endpoints) == 1:
                only = topology.devices[0]
                return only.device_domain, only
            raise IRVerificationError(
                f"Node {node_id!r} has no explicit device_domain under a multi-domain HeterogeneousTopology.",
                node_id=node_id,
            )
        endpoint = endpoints.get(domain)
        if endpoint is None:
            raise IRVerificationError(
                f"Node {node_id!r} references unknown device_domain {domain!r} not declared in HeterogeneousTopology.",
                node_id=node_id,
            )
        return domain, endpoint

    def _estimate(node: Node, module: IRModule) -> NodeScheduleCost:
        domain, endpoint = _resolve_endpoint(type_device_domain(node.type), node.id)
        if node.op in _ZERO_COST_OPS:
            return NodeScheduleCost(0.0, QueueKind.COMPUTE, compute_units=0, bandwidth_pct=0, device_domain=domain)
        kind = queue_kind_for_op(node.op)
        out_bytes = max(1, _tensor_nbytes(node.type))
        in_bytes = sum(
            _tensor_nbytes(module.node_map[inp].type)
            for inp in node.inputs
            if inp in module.node_map
        )
        local_bw = bw_table.get(domain, 500.0)
        if kind is QueueKind.COPY:
            if not node.inputs or node.inputs[0] not in module.node_map:
                raise IRVerificationError(
                    f"Copy node {node.id!r} requires a resolved source input.", node_id=node.id,
                )
            src_idx = 2 if node.op == "mem.scatter" and len(node.inputs) > 2 else 0
            src_domain, _ = _resolve_endpoint(
                type_device_domain(module.node_map[node.inputs[src_idx]].type), node.inputs[src_idx],
            )
            if src_domain != domain:
                link = topology.link_between(src_domain, domain)
                if link is None:
                    raise IRVerificationError(
                        f"Transfer {node.id!r} requires a directed InterconnectLink "
                        f"({src_domain!r} -> {domain!r}) not declared in HeterogeneousTopology.",
                        node_id=node.id,
                    )
                dur_us = link.transfer_duration_us(out_bytes)
            else:
                dur_us = endpoint.cross_stream_sync_us + out_bytes / (local_bw * 1e3)
            return NodeScheduleCost(
                dur_us,
                QueueKind.COPY,
                compute_units=0,
                bandwidth_pct=0,
                device_domain=domain,
                src_device_domain=src_domain,
                dst_device_domain=domain,
            )
        if kind is QueueKind.COLLECTIVE:
            dur_us = endpoint.cross_stream_sync_us + max(1, in_bytes + out_bytes) / (local_bw * 1e3)
            return NodeScheduleCost(
                dur_us, QueueKind.COLLECTIVE, compute_units=0, bandwidth_pct=0, device_domain=domain,
            )
        dur_us = endpoint.cross_stream_sync_us + max(1, in_bytes + out_bytes) / (local_bw * 1e3)
        return NodeScheduleCost(
            dur_us,
            QueueKind.COMPUTE,
            compute_units=endpoint.compute_units,
            bandwidth_pct=50,
            device_domain=domain,
        )

    return _estimate


__all__ = [
    "default_hardware_schedule_cost",
    "default_topology_schedule_cost",
    "queue_kind_for_op",
]
