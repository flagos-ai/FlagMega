# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resource-constrained makespan (RCPSP) CP-SAT scheduling for FlagMega e-graphs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from flagmega.compiler.core.rewrite.egraph.schedule_types import (
    NodeScheduleCost,
    NodeScheduleCostFn,
    ScheduleHardwareBudget,
)
from flagmega.errors import IRVerificationError
from flagmega.ir import IRModule, verify_module
from flagmega.ir.schemas.heterogeneous_topology import HETEROGENEOUS_TOPOLOGY_KEY
from flagmega.ir.schemas.program_order import (
    STREAM_SCHEDULE_KEY,
    NodeStreamBinding,
    QueueKind,
    StreamSchedule,
    assign_streams_by_intervals,
    verify_stream_schedule,
)

_MAX_SCALED_HORIZON = 100_000
_MAX_OBJECTIVE = 10**15
_ZERO_COST_OPS = frozenset({"ir.var", "ir.weight", "ir.const", "builtin.var", "builtin.weight", "builtin.const"})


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


def _choose_tick_scale(raw_durations: Mapping[object, float], max_sync_us: float) -> float:
    total = sum(raw_durations.values()) + max_sync_us * len(raw_durations)
    if total <= 0:
        return 100.0
    for candidate in (100.0, 10.0, 1.0):
        if total * candidate <= _MAX_SCALED_HORIZON:
            return candidate
    return _MAX_SCALED_HORIZON / total


def _to_ticks(duration_us: float, scale: float) -> int:
    if duration_us <= 0.0:
        return 0
    return max(1, int(round(duration_us * scale)))


def _add_pool_cumulative(model, ivs, capacity: int) -> None:
    if not ivs:
        return
    if capacity == 1:
        model.AddNoOverlap(ivs)
    else:
        model.AddCumulative(ivs, [1] * len(ivs), capacity)


def _add_domain_resource_constraints(
    model,
    budget: ScheduleHardwareBudget,
    compute_by_domain,
    bw_by_domain,
    copy_by_domain,
    link_copy_ivs,
    comm_by_domain,
) -> None:
    for domain, (ivs, demands) in compute_by_domain.items():
        if ivs:
            model.AddCumulative(ivs, demands, budget.domain_compute_units(domain))
    for domain, (ivs, demands) in bw_by_domain.items():
        if ivs:
            model.AddCumulative(ivs, demands, budget.domain_bandwidth_capacity(domain))
    for domain, ivs in copy_by_domain.items():
        _add_pool_cumulative(model, ivs, budget.domain_copy_engines(domain))
    for (src_dom, dst_dom), ivs in link_copy_ivs.items():
        link = None if budget.topology is None else budget.topology.link_between(src_dom, dst_dom)
        if budget.topology is not None and link is None:
            raise IRVerificationError(
                f"Scheduled transfer ({src_dom!r} -> {dst_dom!r}) has no InterconnectLink in HeterogeneousTopology."
            )
        engines = budget.domain_copy_engines(dst_dom) if link is None else link.engines
        _add_pool_cumulative(model, ivs, engines)
    for domain, ivs in comm_by_domain.items():
        _add_pool_cumulative(model, ivs, budget.domain_collective_engines(domain))


def _positive_ancestors_through_zero_cost(
    graph, class_map, start_node, durs,
) -> list[tuple[object, tuple[object, ...]]]:
    """Find nearest positive-duration ancestor e-nodes reachable through zero-cost intermediates."""
    results: list[tuple[object, tuple[object, ...]]] = []
    stack: list[tuple[object, tuple[object, ...]]] = [(start_node, (start_node,))]
    visited: set[tuple[object, object]] = set()
    while stack:
        curr, path = stack.pop()
        for child_cid in curr.children:
            child_view = class_map[graph.find(child_cid)]
            for child_node in child_view.nodes:
                key = (curr, child_node)
                if key in visited:
                    continue
                visited.add(key)
                if durs[child_node] > 0:
                    results.append((child_node, (*path, child_node)))
                else:
                    stack.append((child_node, (*path, child_node)))
    return results


def _add_precedence_constraints(
    model, graph, classes, variables, schedule_costs, durs, starts, ends,
    budget: ScheduleHardwareBudget, tick_scale: float,
) -> None:
    class_map = {view.id: view for view in classes}
    for view in classes:
        for node in view.nodes:
            node_sc = schedule_costs[node]
            for child in node.children:
                child_view = class_map[graph.find(child)]
                for child_node in child_view.nodes:
                    child_sc = schedule_costs[child_node]
                    cross_lane = (
                        node_sc.queue_kind != child_sc.queue_kind
                        or node_sc.device_domain != child_sc.device_domain
                    )
                    sync = (
                        _to_ticks(budget.sync_overhead_us(child_sc.device_domain, node_sc.device_domain), tick_scale)
                        if durs[node] > 0 and durs[child_node] > 0 and cross_lane
                        else 0
                    )
                    model.Add(starts[node] >= ends[child_node] + sync).OnlyEnforceIf(
                        [variables[node], variables[child_node]]
                    )
            if durs[node] <= 0:
                continue
            for child in node.children:
                child_view = class_map[graph.find(child)]
                for child_node in child_view.nodes:
                    if durs[child_node] > 0 or not child_node.children:
                        continue
                    for anc_node, path in _positive_ancestors_through_zero_cost(graph, class_map, child_node, durs):
                        anc_sc = schedule_costs[anc_node]
                        if (
                            node_sc.queue_kind != anc_sc.queue_kind
                            or node_sc.device_domain != anc_sc.device_domain
                        ):
                            sync = _to_ticks(
                                budget.sync_overhead_us(anc_sc.device_domain, node_sc.device_domain), tick_scale,
                            )
                            if sync > 0:
                                guards = [variables[node], *(variables[p] for p in path)]
                                model.Add(starts[node] >= ends[anc_node] + sync).OnlyEnforceIf(guards)


def _max_sync_overhead(budget: ScheduleHardwareBudget) -> float:
    max_sync = budget.cross_stream_sync_us
    if budget.topology is not None:
        max_sync = max(
            [max_sync]
            + [ep.cross_stream_sync_us for ep in budget.topology.devices]
            + [link.latency_us for link in budget.topology.links]
        )
    return max_sync


def _validate_topology_domains(nodes, schedule_costs, budget: ScheduleHardwareBudget) -> None:
    if budget.topology is None:
        return
    known = budget.topology.device_map
    for node in nodes:
        if node.op == "egraph.opaque":
            continue
        sc = schedule_costs[node]
        if sc.device_domain not in known:
            raise IRVerificationError(
                f"E-node {node.op!r} references unknown device_domain {sc.device_domain!r} "
                "not declared in HeterogeneousTopology."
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
    """Attach RCPSP interval, precedence, per-domain/per-link cumulative, and makespan objective."""
    del cp_model
    _validate_topology_domains(nodes, schedule_costs, budget)
    raw_durs = {node: schedule_costs[node].duration_us for node in nodes}
    max_sync_us = _max_sync_overhead(budget)
    tick_scale = _choose_tick_scale(raw_durs, max_sync_us)
    max_sync_ticks = _to_ticks(max_sync_us, tick_scale)
    durs = {node: _to_ticks(raw_durs[node], tick_scale) for node in nodes}
    horizon = sum(durs.values()) + max_sync_ticks * len(nodes) + 1

    starts, ends = {}, {}
    compute_by_domain: dict[str, tuple[list[object], list[int]]] = {}
    bw_by_domain: dict[str, tuple[list[object], list[int]]] = {}
    copy_by_domain: dict[str, list[object]] = {}
    link_copy_ivs: dict[tuple[str, str], list[object]] = {}
    comm_by_domain: dict[str, list[object]] = {}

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
        dom = sc.device_domain
        if sc.queue_kind is QueueKind.COMPUTE:
            cap = budget.domain_compute_units(dom)
            demand = sc.compute_units if sc.compute_units > 0 else cap
            ivs, demands = compute_by_domain.setdefault(dom, ([], []))
            ivs.append(iv)
            demands.append(min(cap, demand))
        elif sc.queue_kind is QueueKind.COPY:
            if (
                sc.src_device_domain is not None
                and sc.dst_device_domain is not None
                and sc.src_device_domain != sc.dst_device_domain
            ):
                link_copy_ivs.setdefault((sc.src_device_domain, sc.dst_device_domain), []).append(iv)
                copy_by_domain.setdefault(sc.dst_device_domain, []).append(iv)
            else:
                copy_by_domain.setdefault(dom, []).append(iv)
        elif sc.queue_kind is QueueKind.COLLECTIVE:
            comm_by_domain.setdefault(dom, []).append(iv)
        if sc.bandwidth_pct > 0:
            bw_cap = budget.domain_bandwidth_capacity(dom)
            ivs, demands = bw_by_domain.setdefault(dom, ([], []))
            ivs.append(iv)
            demands.append(min(bw_cap, sc.bandwidth_pct))

    _add_precedence_constraints(
        model, graph, classes, variables, schedule_costs, durs, starts, ends, budget, tick_scale,
    )
    _add_domain_resource_constraints(
        model, budget, compute_by_domain, bw_by_domain, copy_by_domain, link_copy_ivs, comm_by_domain,
    )

    makespan = model.NewIntVar(0, horizon, "makespan")
    if nodes:
        model.AddMaxEquality(makespan, [ends[node] for node in nodes])
    else:
        model.Add(makespan == 0)

    work_bound = sum(durs.values()) + 1
    tie_bound = sum(sum(node.ordinal + 1 for node in view.nodes if not node.original) for view in classes)
    tie_base = tie_bound + 1
    start_bound = horizon * max(1, len(nodes)) + 1
    work_expr = sum(durs[node] * variables[node] for node in nodes)
    start_expr = sum(starts[node] for node in nodes)
    use_work = horizon * work_bound < _MAX_OBJECTIVE
    use_tie = use_work and horizon * work_bound * tie_base < _MAX_OBJECTIVE
    use_asap = use_tie and horizon * work_bound * tie_base * start_bound < _MAX_OBJECTIVE
    if use_asap:
        tie_expr = sum((0 if node.original else node.ordinal + 1) * variables[node] for node in nodes)
        model.Minimize(
            makespan * (work_bound * tie_base * start_bound)
            + work_expr * (tie_base * start_bound)
            + tie_expr * start_bound
            + start_expr
        )
    elif use_tie:
        tie_expr = sum((0 if node.original else node.ordinal + 1) * variables[node] for node in nodes)
        model.Minimize(makespan * (work_bound * tie_base) + work_expr * tie_base + tie_expr)
    elif use_work:
        model.Minimize(makespan * work_bound + work_expr)
    else:
        model.Minimize(makespan)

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
        if dur_ticks <= 0 and node.op in _ZERO_COST_OPS:
            continue
        s_tick = int(solver.Value(scheduled_model.starts[enode]))
        e_tick = int(solver.Value(scheduled_model.ends[enode]))
        selected_by_node_id[node_id] = (enode, s_tick, e_tick, scheduled_model.schedule_costs[enode])

    intervals = tuple(
        (node_id, sc.device_domain, sc.queue_kind, s_tick, e_tick)
        for node_id, (_enode, s_tick, e_tick, sc) in selected_by_node_id.items()
    )
    stream_map = assign_streams_by_intervals(intervals)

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
        domain_cap = scheduled_model.budget.domain_compute_units(sc.device_domain)
        units = (
            (sc.compute_units if sc.compute_units > 0 else domain_cap)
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
                device_domain=sc.device_domain,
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
                **(
                    {"execution_device_domain": entry_map[node.id].device_domain}
                    if entry_map[node.id].device_domain != "default"
                    else {}
                ),
            },
        )
        if node.id in entry_map
        else node
        for node in post_module.nodes
    )
    metadata = {**dict(post_module.metadata), STREAM_SCHEDULE_KEY: schedule.to_data()}
    if scheduled_model.budget.topology is not None and HETEROGENEOUS_TOPOLOGY_KEY not in metadata:
        metadata[HETEROGENEOUS_TOPOLOGY_KEY] = scheduled_model.budget.topology.to_data()
    updated_module = replace(post_module, nodes=updated_nodes, metadata=metadata)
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
    "evaluate_node_schedule_cost",
]
