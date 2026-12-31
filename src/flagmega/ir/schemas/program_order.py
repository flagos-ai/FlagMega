# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dependency order and typed stream schedules for concurrent execution programs."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from heapq import heappop, heappush

from flagmega.errors import IRSchemaError, IRVerificationError

STREAM_SCHEDULE_SCHEMA = "flagmega.stream-schedule/v1"
STREAM_SCHEDULE_KEY = "stream_schedule"


class QueueKind(str, Enum):
    """Hardware execution lane orthogonal to tensor spatial Placement."""

    COMPUTE = "compute"
    COPY = "copy"
    COLLECTIVE = "collective"


@dataclass(frozen=True)
class NodeStreamBinding:
    """Scheduled temporal slot and execution lane for one IR node."""

    node_id: str
    queue_kind: QueueKind
    stream_index: int
    start_us: float
    duration_us: float
    compute_units: int = 0
    depends_on: tuple[str, ...] = ()
    device_domain: str = "default"

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id:
            raise IRSchemaError("NodeStreamBinding requires a non-empty node_id.")
        if (
            not isinstance(self.device_domain, str)
            or not self.device_domain
            or self.device_domain.strip() != self.device_domain
        ):
            raise IRSchemaError(
                f"NodeStreamBinding device_domain must be a non-empty stripped string, got {self.device_domain!r}."
            )
        try:
            kind = QueueKind(self.queue_kind)
        except (TypeError, ValueError) as exc:
            raise IRSchemaError(f"Unknown queue_kind {self.queue_kind!r}.") from exc
        if type(self.stream_index) is not int or self.stream_index < 0:
            raise IRSchemaError(f"stream_index must be a non-negative int, got {self.stream_index!r}.")
        if not math.isfinite(self.start_us) or self.start_us < 0:
            raise IRSchemaError(f"start_us must be finite and non-negative, got {self.start_us!r}.")
        if not math.isfinite(self.duration_us) or self.duration_us < 0:
            raise IRSchemaError(f"duration_us must be finite and non-negative, got {self.duration_us!r}.")
        if type(self.compute_units) is not int or self.compute_units < 0:
            raise IRSchemaError(f"compute_units must be a non-negative int, got {self.compute_units!r}.")
        deps = tuple(self.depends_on)
        if any(not isinstance(dep, str) or not dep for dep in deps) or len(set(deps)) != len(deps):
            raise IRSchemaError("NodeStreamBinding depends_on entries must be unique non-empty node ids.")
        object.__setattr__(self, "queue_kind", kind)
        object.__setattr__(self, "start_us", float(self.start_us))
        object.__setattr__(self, "duration_us", float(self.duration_us))
        object.__setattr__(self, "depends_on", deps)

    @property
    def end_us(self) -> float:
        return self.start_us + self.duration_us

    def to_data(self) -> dict[str, object]:
        data: dict[str, object] = {
            "node_id": self.node_id,
            "queue_kind": self.queue_kind.value,
            "stream_index": self.stream_index,
            "start_us": self.start_us,
            "duration_us": self.duration_us,
            "compute_units": self.compute_units,
            "depends_on": list(self.depends_on),
        }
        if self.device_domain != "default":
            data["device_domain"] = self.device_domain
        return data

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> NodeStreamBinding:
        if not isinstance(data, Mapping):
            raise IRSchemaError("NodeStreamBinding payload must be a mapping.")
        return cls(
            node_id=str(data["node_id"]),
            queue_kind=QueueKind(data["queue_kind"]),
            stream_index=int(data["stream_index"]),
            start_us=float(data["start_us"]),
            duration_us=float(data["duration_us"]),
            compute_units=int(data.get("compute_units", 0)),
            depends_on=tuple(str(dep) for dep in data.get("depends_on", ())),
            device_domain=str(data.get("device_domain", "default")),
        )


@dataclass(frozen=True)
class StreamSchedule:
    """First-class IR concurrent execution schedule with makespan and stream lanes."""

    makespan_us: float
    total_work_us: float
    entries: tuple[NodeStreamBinding, ...]
    cost_model: str = "egraph-makespan/v1"

    def __post_init__(self) -> None:
        if not math.isfinite(self.makespan_us) or self.makespan_us < 0:
            raise IRSchemaError("StreamSchedule makespan_us must be finite and non-negative.")
        if not math.isfinite(self.total_work_us) or self.total_work_us < 0:
            raise IRSchemaError("StreamSchedule total_work_us must be finite and non-negative.")
        if not isinstance(self.cost_model, str) or not self.cost_model:
            raise IRSchemaError("StreamSchedule requires a non-empty cost_model identifier.")
        entries = tuple(self.entries)
        if any(not isinstance(entry, NodeStreamBinding) for entry in entries):
            raise IRSchemaError("StreamSchedule entries must be NodeStreamBinding instances.")
        ids = tuple(entry.node_id for entry in entries)
        if len(set(ids)) != len(ids):
            raise IRSchemaError("StreamSchedule node_ids must be unique.")
        object.__setattr__(self, "makespan_us", float(self.makespan_us))
        object.__setattr__(self, "total_work_us", float(self.total_work_us))
        object.__setattr__(self, "entries", entries)

    @property
    def entry_map(self) -> dict[str, NodeStreamBinding]:
        return {entry.node_id: entry for entry in self.entries}

    @property
    def stream_count(self) -> int:
        return len({(entry.device_domain, entry.queue_kind, entry.stream_index) for entry in self.entries})

    @property
    def device_domains(self) -> tuple[str, ...]:
        seen: list[str] = []
        for entry in self.entries:
            if entry.device_domain not in seen:
                seen.append(entry.device_domain)
        return tuple(seen)

    def binding_for(self, node_id: str) -> NodeStreamBinding | None:
        for entry in self.entries:
            if entry.node_id == node_id:
                return entry
        return None

    def to_data(self) -> dict[str, object]:
        return {
            "schema": STREAM_SCHEDULE_SCHEMA,
            "cost_model": self.cost_model,
            "makespan_us": self.makespan_us,
            "total_work_us": self.total_work_us,
            "entries": [entry.to_data() for entry in self.entries],
        }

    @classmethod
    def from_data(cls, data: Mapping[str, object]) -> StreamSchedule:
        if not isinstance(data, Mapping) or data.get("schema") != STREAM_SCHEDULE_SCHEMA:
            raise IRSchemaError(f"Expected StreamSchedule schema {STREAM_SCHEDULE_SCHEMA!r}.")
        raw_entries = data.get("entries", ())
        if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
            raise IRSchemaError("StreamSchedule entries must be a sequence.")
        return cls(
            makespan_us=float(data["makespan_us"]),
            total_work_us=float(data["total_work_us"]),
            entries=tuple(NodeStreamBinding.from_data(item) for item in raw_entries),
            cost_model=str(data.get("cost_model", "egraph-makespan/v1")),
        )


def assign_streams_by_intervals(
    intervals: Sequence[tuple[str, QueueKind, int, int] | tuple[str, str, QueueKind, int, int]],
) -> dict[str, int]:
    """Assign provably minimal non-overlapping stream indices via interval-graph coloring.

    Intervals are ``(node_id, queue_kind, start_tick, end_tick)`` or
    ``(node_id, device_domain, queue_kind, start_tick, end_tick)`` and are
    colored independently per ``(device_domain, queue_kind)`` so lanes across
    different device domains and hardware queues stay distinct.
    """
    by_lane: dict[tuple[str, QueueKind], list[tuple[int, int, str]]] = {}
    domain_order: list[str] = []
    for item in intervals:
        if len(item) == 5:
            node_id, device_domain, queue_kind, start_tick, end_tick = item
        else:
            node_id, queue_kind, start_tick, end_tick = item
            device_domain = "default"
        if device_domain not in domain_order:
            domain_order.append(device_domain)
        by_lane.setdefault((device_domain, QueueKind(queue_kind)), []).append((start_tick, end_tick, node_id))

    result: dict[str, int] = {}
    next_stream = 0
    for device_domain in domain_order:
        for queue_kind in (QueueKind.COMPUTE, QueueKind.COPY, QueueKind.COLLECTIVE):
            items = by_lane.get((device_domain, queue_kind))
            if not items:
                continue
            positive = sorted(
                (item for item in items if item[1] > item[0]), key=lambda item: (item[0], item[1], item[2]),
            )
            zero_dur = sorted((item for item in items if item[1] <= item[0]), key=lambda item: (item[0], item[2]))
            lane_streams: list[int] = []
            active: list[tuple[int, int]] = []  # (end_tick, stream_index)
            for start_tick, end_tick, node_id in positive:
                if active and active[0][0] <= start_tick:
                    _, stream_index = heappop(active)
                else:
                    stream_index = next_stream
                    next_stream += 1
                    lane_streams.append(stream_index)
                result[node_id] = stream_index
                heappush(active, (end_tick, stream_index))
            if zero_dur:
                if not lane_streams:
                    lane_streams.append(next_stream)
                    next_stream += 1
                for _start_tick, _end_tick, node_id in zero_dur:
                    result[node_id] = lane_streams[0]
    return result


def verify_stream_schedule(module, schedule: StreamSchedule | Mapping[str, object]) -> StreamSchedule:
    """Validate a StreamSchedule against an IRModule's nodes, DAG precedence, and lanes."""
    parsed = schedule if isinstance(schedule, StreamSchedule) else StreamSchedule.from_data(schedule)
    by_id = parsed.entry_map
    node_map = getattr(module, "node_map", {})
    eps = 1e-6

    visiting: set[str] = set()
    visited: set[str] = set()

    def _check_acyclic(nid: str) -> None:
        if nid in visited:
            return
        if nid in visiting:
            raise IRVerificationError(f"StreamSchedule contains a dependency cycle through {nid!r}.")
        visiting.add(nid)
        for parent in by_id[nid].depends_on:
            if parent not in by_id:
                raise IRVerificationError(
                    f"StreamSchedule node {nid!r} depends on unscheduled node {parent!r}."
                )
            _check_acyclic(parent)
        visiting.remove(nid)
        visited.add(nid)

    by_lane: dict[tuple[str, QueueKind, int], list[NodeStreamBinding]] = {}
    for entry in parsed.entries:
        if node_map and entry.node_id not in node_map:
            raise IRVerificationError(f"StreamSchedule references unknown node {entry.node_id!r}.")
        _check_acyclic(entry.node_id)
        for parent in entry.depends_on:
            parent_entry = by_id[parent]
            if entry.start_us + eps < parent_entry.end_us:
                raise IRVerificationError(
                    f"StreamSchedule node {entry.node_id!r} starts at {entry.start_us}us before "
                    f"dependency {parent!r} finishes at {parent_entry.end_us}us."
                )
        by_lane.setdefault((entry.device_domain, entry.queue_kind, entry.stream_index), []).append(entry)

    for lane, entries in by_lane.items():
        ordered = sorted(entries, key=lambda item: (item.start_us, item.end_us, item.node_id))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if prev.duration_us > 0 and curr.duration_us > 0 and curr.start_us + eps < prev.end_us:
                raise IRVerificationError(
                    f"StreamSchedule lane {lane} has overlapping intervals "
                    f"{prev.node_id!r} [{prev.start_us}, {prev.end_us}] and "
                    f"{curr.node_id!r} [{curr.start_us}, {curr.end_us}]."
                )
    return parsed


def module_stream_schedule(module) -> StreamSchedule | None:
    """Return the verified StreamSchedule attached to ``module.metadata``, or None."""
    raw = module.metadata.get(STREAM_SCHEDULE_KEY)
    if raw is None:
        return None
    return verify_stream_schedule(module, raw)


def program_ancestors(programs):
    """Return transitive predecessors, or None for the original serial ABI.

    An explicit DAG is supplied on every program, including roots with an
    empty depends_on tuple. Its stored order is topological and deterministic.
    """
    if programs is None or not any(isinstance(p, Mapping) and "depends_on" in p for p in programs):
        return None
    ancestors = {}
    for program in programs:
        if not isinstance(program, Mapping):
            raise IRVerificationError("Execution program dependency entries must be mappings.")
        symbol, dependencies = program.get("symbol"), program.get("depends_on")
        if (
            not isinstance(symbol, str)
            or not symbol
            or symbol in ancestors
            or not isinstance(dependencies, (tuple, list))
            or any(not isinstance(p, str) or p not in ancestors for p in dependencies)
            or len(set(dependencies)) != len(dependencies)
        ):
            raise IRVerificationError(
                "Execution program dependencies must be explicit, unique and refer to earlier programs."
            )
        ancestors[symbol] = frozenset(dependencies).union(*(ancestors[p] for p in dependencies))
    return ancestors


def program_stream_indices(programs, *, policy="critical_path_v2"):
    """Use a minimum chain cover, with a declared secondary scheduling policy.

    The v2 policy retains the longest dependency path on stable stream chains.
    Serialized artifacts without a policy retain their original v1 mapping;
    codegen and runtime pass that legacy policy explicitly when verifying them.
    """
    if policy not in {"minimum_chains_v1", "critical_path_v2"}:
        raise IRVerificationError("Unknown kernel program stream policy.")
    ancestors = program_ancestors(programs)
    if ancestors is None:
        return None
    if policy == "minimum_chains_v1":
        return _minimum_chain_stream_indices(programs)
    return _critical_path_stream_indices(programs, ancestors)


def _minimum_chain_stream_indices(programs):
    """Cover the partial order with a minimum number of stable stream chains.

    Only already ordered programs share a stream, so a fork after a common
    prefix retains the same parallelism as independent entry roots. Maximum
    bipartite matching on the transitive order gives a minimum chain cover.
    """
    ancestors = program_ancestors(programs)
    if ancestors is None:
        return None
    symbols = tuple(ancestors)
    indices = {symbol: index for index, symbol in enumerate(symbols)}
    successors = [[] for _ in symbols]
    for index, symbol in enumerate(symbols):
        for parent in ancestors[symbol]:
            successors[indices[parent]].append(index)
    left_match, right_match = {}, {}
    for origin in range(len(symbols)):
        pending, visited = deque((origin,)), {origin}
        predecessor = {}
        terminal = None
        while pending and terminal is None:
            left = pending.popleft()
            for right in successors[left]:
                if right in predecessor:
                    continue
                predecessor[right] = left
                if right not in right_match:
                    terminal = right
                    break
                other = right_match[right]
                if other not in visited:
                    visited.add(other)
                    pending.append(other)
        while terminal is not None:
            left = predecessor[terminal]
            previous = left_match.get(left)
            left_match[left] = terminal
            right_match[terminal] = left
            terminal = previous
    streams = {}
    roots = (index for index in range(len(symbols)) if index not in right_match)
    for stream, root in enumerate(roots):
        index = root
        while index is not None:
            streams[symbols[index]] = stream
            index = left_match.get(index)
    return {symbol: streams[symbol] for symbol in symbols}


def _critical_path_stream_indices(programs, verified_ancestors):
    """Maximize cardinality first, then critical and direct adjacencies.

    Matching only transitive dependency edges adds no serialization. Successive
    shortest augmenting paths preserve the minimum stream count; their costs
    resolve ties in favor of the longest path without naming any operators.
    """
    symbols = [p['symbol'] for p in programs]
    indices = {s: i for i, s in enumerate(symbols)}
    parents = [tuple(indices[s] for s in p['depends_on']) for p in programs]
    ancestors = [{indices[s] for s in verified_ancestors[symbol]} for symbol in symbols]
    depth = []
    for ps in parents:
        depth.append(1 + max((depth[p] for p in ps), default=0))
    successors = [[] for _ in symbols]
    for i, ps in enumerate(parents):
        for p in ps:
            successors[p].append(i)
    tail = [1] * len(symbols)
    for i in reversed(range(len(symbols))):
        tail[i] = 1 + max((tail[s] for s in successors[i]), default=0)
    longest = max(depth, default=0)
    n = len(symbols)
    src, sink = (2 * n, 2 * n + 1)
    graph = [[] for _ in range(2 * n + 2)]

    def edge(a, b, cost):
        forward = [b, 1, cost, len(graph[b])]
        backward = [a, 0, -cost, len(graph[a])]
        graph[a].append(forward)
        graph[b].append(backward)
    for i in range(n):
        edge(src, i, 0)
        edge(n + i, sink, 0)
    for right, ps in enumerate(ancestors):
        for left in sorted(ps):
            critical = depth[left] + tail[right] == longest
            direct = left in parents[right]
            cost = (0 if critical else n + 1) + (0 if direct else 1)
            edge(left, n + right, cost)
    potential = [0] * len(graph)
    _balance_critical_path_chains(graph, src, potential, sink)
    left_match = {left: b - n for left in range(n) for b, cap, _, _ in graph[left] if n <= b < 2 * n and cap == 0}
    right_match = set(left_match.values())
    result = {}
    for stream, root in enumerate(i for i in range(n) if i not in right_match):
        i = root
        while i is not None:
            result[symbols[i]] = stream
            i = left_match.get(i)
    assert len(result) == n
    return result


def _balance_critical_path_chains(graph, src, potential, sink):
    while True:
        dist = [float('inf')] * len(graph)
        previous = [None] * len(graph)
        dist[src] = 0
        pending = [(0, src)]
        while pending:
            distance, a = heappop(pending)
            if distance != dist[a]:
                continue
            for j, (b, cap, cost, _) in enumerate(graph[a]):
                if not cap:
                    continue
                candidate = distance + cost + potential[a] - potential[b]
                if candidate < dist[b]:
                    dist[b] = candidate
                    previous[b] = (a, j)
                    heappush(pending, (candidate, b))
        if previous[sink] is None:
            break
        for i, distance in enumerate(dist):
            if distance != float('inf'):
                potential[i] += distance
        b = sink
        while b != src:
            a, j = previous[b]
            e = graph[a][j]
            e[1] -= 1
            graph[b][e[3]][1] += 1
            b = a
