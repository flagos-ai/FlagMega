# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resource-constrained makespan (RCPSP) CP-SAT scheduling for FlagMega e-graphs."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, Node, logical_type, verify_module
from flagmega.ir.schemas.program_order import (
    STREAM_SCHEDULE_KEY,
    NodeStreamBinding,
    QueueKind,
    StreamSchedule,
    assign_streams_by_intervals,
    verify_stream_schedule,
)

_MAX_SCALED_HORIZON = 1_000_000


@dataclass(frozen=True)
class ScheduleHardwareBudget:
    """Hardware-agnostic execution queue capacities consumed by e-graph scheduling."""

    compute_units: int = 1
    bandwidth_capacity: int = 100
    copy_engines: int = 1
    collective_engines: int = 1
    cross_stream_sync_us: float = 0.0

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


@dataclass(frozen=True)
class NodeScheduleCost:
    """Temporal duration, queue lane, and resource footprint for one candidate e-node."""

    duration_us: float
    queue_kind: QueueKind = QueueKind.COMPUTE
    compute_units: int = 0
    bandwidth_pct: int = 0

    def __post_init__(self) -> None:
        if not math.isfinite(self.duration_us) or self.duration_us < 0:
            raise ValueError(f"NodeScheduleCost.duration_us must be finite and >= 0, got {self.duration_us!r}.")
        kind = QueueKind(self.queue_kind)
        if type(self.compute_units) is not int or self.compute_units < 0:
            raise ValueError(f"NodeScheduleCost.compute_units must be >= 0, got {self.compute_units!r}.")
        if type(self.bandwidth_pct) is not int or self.bandwidth_pct < 0:
            raise ValueError(f"NodeScheduleCost.bandwidth_pct must be >= 0, got {self.bandwidth_pct!r}.")
        object.__setattr__(self, "duration_us", float(self.duration_us))
        object.__setattr__(self, "queue_kind", kind)


NodeScheduleCostFn = Callable[[Node, IRModule], NodeScheduleCost]


def _tensor_nbytes(value_type) -> int:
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
        if node.op in {"ir.var", "ir.weight", "ir.const"}:
            return NodeScheduleCost(0.0, QueueKind.COMPUTE, compute_units=0, bandwidth_pct=0)
        in_bytes = sum(
            _tensor_nbytes(module.node_map[inp].type)
            for inp in node.inputs
            if inp in module.node_map
        )
        out_bytes = _tensor_nbytes(node.type)
        total_bytes = max(1, in_bytes + out_bytes)
        if node.op.startswith("mem.bank_stage") or node.op.startswith("mem.copy"):
            dur_us = launch_us + total_bytes / (host_gb_s * 1e3)
            return NodeScheduleCost(dur_us, QueueKind.COPY, compute_units=0, bandwidth_pct=0)
        if node.op.startswith("distributed."):
            dur_us = launch_us + total_bytes / (dram_gb_s * 1e3)
            return NodeScheduleCost(dur_us, QueueKind.COLLECTIVE, compute_units=0, bandwidth_pct=0)
        dur_us = launch_us + total_bytes / (dram_gb_s * 1e3)
        return NodeScheduleCost(dur_us, QueueKind.COMPUTE, compute_units=budget.compute_units, bandwidth_pct=50)

    return _estimate


@dataclass(frozen=True)
class ScheduledCPSATModel:
    """Handles to CP-SAT interval variables and tick scaling for post-solve extraction."""

    starts: Mapping[object, object]
    ends: Mapping[object, object]
    makespan: object
    durations_ticks: Mapping[object, int]
    schedule_costs: Mapping[object, NodeScheduleCost]
    tick_scale: float
    budget: ScheduleHardwareBudget


def _choose_tick_scale(raw_durations: Mapping[object, float], sync_us: float) -> float:
    total = sum(raw_durations.values()) + sync_us * len(raw_durations)
    if total <= 0:
        return 1_000.0
    for candidate in (1_000.0, 100.0, 10.0, 1.0):
        if total * candidate <= _MAX_SCALED_HORIZON:
            return candidate
    return max(1e-3, _MAX_SCALED_HORIZON / total)


def _to_ticks(duration_us: float, scale: float) -> int:
    if duration_us <= 0.0:
        return 0
    return max(1, int(round(duration_us * scale)))


def _add_cumulative_resource_constraints(
    model,
    budget: ScheduleHardwareBudget,
    compute_ivs,
    compute_demands,
    bw_ivs,
    bw_demands,
    copy_ivs,
    comm_ivs,
) -> None:
    if compute_ivs:
        model.AddCumulative(compute_ivs, compute_demands, budget.compute_units)
    if bw_ivs:
        model.AddCumulative(bw_ivs, bw_demands, budget.bandwidth_capacity)
    if copy_ivs:
        if budget.copy_engines == 1:
            model.AddNoOverlap(copy_ivs)
        else:
            model.AddCumulative(copy_ivs, [1] * len(copy_ivs), budget.copy_engines)
    if comm_ivs:
        if budget.collective_engines == 1:
            model.AddNoOverlap(comm_ivs)
        else:
            model.AddCumulative(comm_ivs, [1] * len(comm_ivs), budget.collective_engines)


def _add_precedence_constraints(
    model, graph, classes, variables, schedule_costs, durs, starts, ends, sync_ticks: int,
) -> None:
    class_map = {view.id: view for view in classes}
    for view in classes:
        for node in view.nodes:
            node_sc = schedule_costs[node]
            for child in node.children:
                child_view = class_map[graph.find(child)]
                for child_node in child_view.nodes:
                    child_sc = schedule_costs[child_node]
                    sync = (
                        sync_ticks
                        if durs[node] > 0 and durs[child_node] > 0 and node_sc.queue_kind != child_sc.queue_kind
                        else 0
                    )
                    model.Add(starts[node] >= ends[child_node] + sync).OnlyEnforceIf(
                        [variables[node], variables[child_node]]
                    )


def add_schedule_constraints(
    cp_model,
    model,
    graph,
    classes,
    nodes,
    variables,
    schedule_costs: Mapping[object, NodeScheduleCost],
    budget: ScheduleHardwareBudget,
) -> ScheduledCPSATModel:
    """Attach RCPSP interval, precedence, cumulative resource, and makespan objective."""
    raw_durs = {node: schedule_costs[node].duration_us for node in nodes}
    tick_scale = _choose_tick_scale(raw_durs, budget.cross_stream_sync_us)
    sync_ticks = _to_ticks(budget.cross_stream_sync_us, tick_scale)
    durs = {node: _to_ticks(raw_durs[node], tick_scale) for node in nodes}
    horizon = sum(durs.values()) + sync_ticks * len(nodes) + 1

    starts = {}
    ends = {}
    compute_ivs, compute_demands = [], []
    bw_ivs, bw_demands = [], []
    copy_ivs, comm_ivs = [], []

    for index, node in enumerate(nodes):
        dur = durs[node]
        var = variables[node]
        s_var = model.NewIntVar(0, horizon, f"s_{index}")
        e_var = model.NewIntVar(0, horizon, f"e_{index}")
        iv = model.NewOptionalIntervalVar(s_var, dur, e_var, var, f"iv_{index}")
        model.Add(s_var == 0).OnlyEnforceIf(var.Not())
        model.Add(e_var == 0).OnlyEnforceIf(var.Not())
        starts[node] = s_var
        ends[node] = e_var
        if dur <= 0:
            continue
        sc = schedule_costs[node]
        if sc.queue_kind is QueueKind.COMPUTE:
            demand = sc.compute_units if sc.compute_units > 0 else budget.compute_units
            compute_ivs.append(iv)
            compute_demands.append(min(budget.compute_units, demand))
        elif sc.queue_kind is QueueKind.COPY:
            copy_ivs.append(iv)
        elif sc.queue_kind is QueueKind.COLLECTIVE:
            comm_ivs.append(iv)
        if sc.bandwidth_pct > 0:
            bw_ivs.append(iv)
            bw_demands.append(min(budget.bandwidth_capacity, sc.bandwidth_pct))

    _add_precedence_constraints(model, graph, classes, variables, schedule_costs, durs, starts, ends, sync_ticks)
    _add_cumulative_resource_constraints(
        model, budget, compute_ivs, compute_demands, bw_ivs, bw_demands, copy_ivs, comm_ivs,
    )

    makespan = model.NewIntVar(0, horizon, "makespan")
    if nodes:
        model.AddMaxEquality(makespan, [ends[node] for node in nodes])
    else:
        model.Add(makespan == 0)

    work_bound = sum(durs.values()) + 1
    tie_bound = sum(sum(node.ordinal + 1 for node in view.nodes if not node.original) for view in classes)
    tie_base = tie_bound + 1
    use_tie = horizon * work_bound * tie_base < 10**15
    work_expr = sum(durs[node] * variables[node] for node in nodes)
    if use_tie:
        tie_expr = sum((0 if node.original else node.ordinal + 1) * variables[node] for node in nodes)
        model.Minimize(makespan * (work_bound * tie_base) + work_expr * tie_base + tie_expr)
    else:
        model.Minimize(makespan * work_bound + work_expr)

    return ScheduledCPSATModel(
        starts=starts,
        ends=ends,
        makespan=makespan,
        durations_ticks=durs,
        schedule_costs=schedule_costs,
        tick_scale=tick_scale,
        budget=budget,
    )


def attach_materialized_stream_schedule(
    post_module: IRModule,
    classes,
    class_to_node_id: Mapping[int, str],
    picks: Mapping[object, bool],
    solver,
    scheduled_model: ScheduledCPSATModel,
    *,
    cost_model: str,
) -> tuple[IRModule, StreamSchedule]:
    """Build and attach a verified ``StreamSchedule`` onto ``post_module``."""
    enode_to_class = {enode: view.id for view in classes for enode in view.nodes}
    selected_by_node_id: dict[str, tuple[object, int, int, NodeScheduleCost]] = {}
    scale = scheduled_model.tick_scale
    for enode, picked in picks.items():
        if not picked or enode.op == "egraph.opaque":
            continue
        class_id = enode_to_class.get(enode)
        node_id = None if class_id is None else class_to_node_id.get(class_id)
        if node_id is None or node_id not in post_module.node_map:
            continue
        dur_ticks = scheduled_model.durations_ticks[enode]
        node = post_module.node_map[node_id]
        if dur_ticks <= 0 and node.op in {"ir.var", "ir.weight", "ir.const"}:
            continue
        s_tick = int(solver.Value(scheduled_model.starts[enode]))
        e_tick = int(solver.Value(scheduled_model.ends[enode]))
        selected_by_node_id[node_id] = (enode, s_tick, e_tick, scheduled_model.schedule_costs[enode])

    intervals = tuple(
        (node_id, sc.queue_kind, s_tick, e_tick)
        for node_id, (_enode, s_tick, e_tick, sc) in selected_by_node_id.items()
    )
    stream_map = assign_streams_by_intervals(intervals)

    # Resolve direct dependencies within the scheduled node set (walking through unscheduled inputs).
    def _scheduled_deps(nid: str) -> tuple[str, ...]:
        found: list[str] = []
        seen: set[str] = set()
        stack = list(reversed(post_module.node_map[nid].inputs))
        while stack:
            inp = stack.pop()
            if inp in seen or inp not in post_module.node_map:
                continue
            seen.add(inp)
            if inp in selected_by_node_id:
                found.append(inp)
            else:
                stack.extend(reversed(post_module.node_map[inp].inputs))
        return tuple(dict.fromkeys(found))

    entries: list[NodeStreamBinding] = []
    for node in post_module.nodes:
        if node.id not in selected_by_node_id:
            continue
        _enode, s_tick, e_tick, sc = selected_by_node_id[node.id]
        units = (
            (sc.compute_units if sc.compute_units > 0 else scheduled_model.budget.compute_units)
            if sc.queue_kind is QueueKind.COMPUTE and e_tick > s_tick
            else 0
        )
        entries.append(
            NodeStreamBinding(
                node_id=node.id,
                queue_kind=sc.queue_kind,
                stream_index=stream_map[node.id],
                start_us=s_tick / scale,
                duration_us=(e_tick - s_tick) / scale,
                compute_units=units,
                depends_on=_scheduled_deps(node.id),
            )
        )

    makespan_us = int(solver.Value(scheduled_model.makespan)) / scale
    total_work_us = sum(entry.duration_us for entry in entries)
    schedule = StreamSchedule(
        makespan_us=makespan_us,
        total_work_us=total_work_us,
        entries=tuple(entries),
        cost_model=cost_model,
    )
    entry_map = schedule.entry_map
    updated_nodes = tuple(
        replace(
            node,
            metadata={
                **dict(node.metadata),
                "execution_queue": entry_map[node.id].queue_kind.value,
                "execution_stream": entry_map[node.id].stream_index,
            },
        )
        if node.id in entry_map
        else node
        for node in post_module.nodes
    )
    updated_module = replace(
        post_module,
        nodes=updated_nodes,
        metadata={**dict(post_module.metadata), STREAM_SCHEDULE_KEY: schedule.to_data()},
    )
    verified_module = verify_module(updated_module)
    verified_schedule = verify_stream_schedule(verified_module, schedule)
    return verified_module, verified_schedule


def evaluate_node_schedule_cost(fn: NodeScheduleCostFn, node, module: IRModule) -> NodeScheduleCost:
    """Safely evaluate ``NodeScheduleCostFn`` for one e-node."""
    if node.op == "egraph.opaque":
        return NodeScheduleCost(0.0, QueueKind.COMPUTE, compute_units=0, bandwidth_pct=0)
    value = fn(node.node, module)
    if not isinstance(value, NodeScheduleCost):
        raise IRVerificationError(
            f"EGraph schedule_cost for {node.op!r} must return NodeScheduleCost, got {type(value).__name__}.",
            node_id=node.source_node,
        )
    return value


__all__ = [
    "NodeScheduleCost",
    "NodeScheduleCostFn",
    "ScheduleHardwareBudget",
    "ScheduledCPSATModel",
    "add_schedule_constraints",
    "attach_materialized_stream_schedule",
    "default_hardware_schedule_cost",
    "evaluate_node_schedule_cost",
]
