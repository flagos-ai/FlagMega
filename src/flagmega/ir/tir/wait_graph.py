# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build and verify the expanded heterogeneous worker wait graph."""

from collections import defaultdict, deque
from dataclasses import replace

from flagmega.ir.tir.heterogeneous import ChannelBarrier, KernelPhaseInvoke, WorkerCall
from flagmega.ir.tir.heterogeneous_verify import _fields, _reject, _verify_source_order, exchange_ranges
from flagmega.ir.tir.kernels.kernel_invoke import KernelInvoke
from flagmega.ir.tir.nodes.barrier import Barrier


def verify_wait_graph(module, program, plan, workers, exchanges):
    _WaitGraph(module, program, plan, workers, exchanges).verify()


class _WaitGraph:
    def __init__(self, module, program, plan, workers, exchanges):
        self.module = module
        self.program = program
        self.plan = plan
        self.workers = workers
        self.exchanges = exchanges
        self.graph = defaultdict(set)
        self.events = defaultdict(dict)
        self.phases = defaultdict(dict)
        self.accesses = []
        self.sequence_keys = {}
        self.channel_sequences = {}
        self.expanded_count = 0
        self.source_contexts = []

    def expand(self, name, path, offset, stack):
        if name in stack:
            _reject(self.module, "recursive worker calls are unsupported.")
        worker = self.workers[name]
        local, starts, bounds, barriers = {}, {}, {}, []
        order = []
        statements = _fields(self.module, worker.function.body)
        for index, value in enumerate(statements):
            if isinstance(value, WorkerCall):
                child = self.expand(
                    value.invocation.callee, (*path, value.call_id), offset + value.phase_offset, (*stack, name)
                )
                if child:
                    local[value.call_id] = child[-1]
                    starts[value.call_id] = child[0]
                    bounds[value.call_id] = (child[0], child[-1])
                    order.extend(child)
                continue
            self.expanded_count += 1
            if self.expanded_count > 100000:
                _reject(self.module, "bounded worker expansion exceeds 100000 events.")
            if isinstance(value, Barrier):
                key = (worker.domain, *path, ("barrier", index))
                barriers.append((value, key))
            else:
                key = (worker.domain, *path, value.call_id)
                local[value.call_id] = key
                starts[value.call_id] = key
            self.graph[key]
            order.append(key)
            if isinstance(value, ChannelBarrier):
                self.record_event(value, path, offset, key)
            elif isinstance(value, KernelPhaseInvoke):
                channel = (*path, value.exchange)
                self.phases[channel][value.phase] = key
                exchange = self.exchanges[value.exchange]
                ranges = exchange_ranges(
                    exchange, {"prepare": "publish", "execute": "complete", "finish": "observe"}[value.phase]
                )
                self.accesses.extend((key, r, channel) for r in ranges)
                if worker.domain == self.plan.host_domain:
                    first = bounds.get(value.origin_call_id, (key, key))[0]
                    bounds[value.origin_call_id] = (first, key)
                    if value.phase == "finish":
                        local[value.origin_call_id] = key
            elif isinstance(value, KernelInvoke):
                bounds[value.call_id] = (key, key)
        for before, after in zip(order, order[1:], strict=False):
            self.graph[before].add(after)
        for value in statements:
            dependencies = (
                value.after
                if isinstance(value, ChannelBarrier)
                else (value.dependencies if isinstance(value, KernelPhaseInvoke) else ())
            )
            for dependency in dependencies:
                if dependency not in local:
                    _reject(self.module, f"worker dependency {dependency!r} is unresolved.")
                self.graph[local[dependency]].add(starts[value.call_id])
        if worker.domain == self.plan.host_domain:
            self.source_contexts.append((worker.source_function, bounds, barriers))
        return order

    def record_event(self, value, path, offset, key):
        if value.epoch_resource != self.program.launch.epoch_resource:
            _reject(self.module, "channel epoch differs from the program launch.")
        channel = (*path, value.exchange)
        self.events[channel][value.event] = key
        sequence = offset + value.sequence
        if sequence >= 2**32:
            _reject(self.module, "phase sequence overflows uint32.")
        previous = self.sequence_keys.setdefault(sequence, channel)
        if previous != channel:
            _reject(self.module, "different exchanges reuse one invocation phase sequence.")
        if self.channel_sequences.setdefault(channel, sequence) != sequence:
            _reject(self.module, "events for one exchange disagree on their phase sequence.")

    def verify(self):
        self.expand(self.program.launch.host_entry, (), 0, ())
        self.expand(self.program.launch.device_entry, (), 0, ())
        count = self.workers[self.program.launch.host_entry].phase_count
        if count != len(self.sequence_keys) or set(self.sequence_keys) != set(range(1, count + 1)):
            _reject(self.module, "invocation phase sequences must exactly cover the bounded range.")
        if set(self.events) != set(self.phases):
            _reject(self.module, "channel events and computation phases differ.")
        for channel in self.events:
            e, p = self.events[channel], self.phases[channel]
            chain = (
                p["prepare"],
                e["publish"],
                e["acquire"],
                p["execute"],
                e["complete"],
                e["observe"],
                p["finish"],
                e["reclaim"],
            )
            for before, after in zip(chain, chain[1:], strict=False):
                self.graph[before].add(after)
        for sequence, channel in self.sequence_keys.items():
            if sequence > self.plan.slots:
                prior = self.sequence_keys[sequence - self.plan.slots]
                self.graph[self.events[prior]["reclaim"]].add(self.phases[channel]["prepare"])
        reachable = _worker_reachability(self.module, self.graph)
        _verify_source_order(self.module, self.source_contexts, reachable)
        self.verify_aliases(reachable)

    def verify_aliases(self, reachable):
        from flagmega.ir.bufferization.accesses.range_overlap import byte_spans_may_overlap

        resolved_accesses = [
            (
                key,
                channel,
                replace(
                    value,
                    offset=value.offset
                    + (self.channel_sequences[channel] - 1)
                    % self.plan.slots
                    * self.exchanges[channel[-1]].slot_stride_bytes,
                ),
            )
            for key, value, channel in self.accesses
        ]
        for index, (left, left_channel, a) in enumerate(resolved_accesses):
            for right, right_channel, b in resolved_accesses[index + 1 :]:
                if left == right or a.physical_id != b.physical_id or a.storage != b.storage:
                    continue
                if a.mode == b.mode == "read" or not byte_spans_may_overlap(
                    None, None, a.offset, a.nbytes, b.offset, b.nbytes
                ):
                    continue
                if left_channel != right_channel:
                    left_reclaimed = (
                        self.phases[right_channel]["prepare"]
                        in reachable[self.events[left_channel]["reclaim"]]
                    )
                    right_reclaimed = (
                        self.phases[left_channel]["prepare"]
                        in reachable[self.events[right_channel]["reclaim"]]
                    )
                    if not left_reclaimed and not right_reclaimed:
                        _reject(
                            self.module,
                            "unordered alias hazard: overlapping exchange payloads reuse storage before prior reclaim.",
                        )
                elif right not in reachable[left] and left not in reachable[right]:
                    _reject(self.module, "unordered alias hazard between exchange ownership phases.")


def _worker_reachability(module, graph):
    indegree = dict.fromkeys(graph, 0)
    for targets in graph.values():
        for target in targets:
            indegree[target] += 1
    ready = deque(key for key, value in indegree.items() if not value)
    ordered = []
    while ready:
        key = ready.popleft()
        ordered.append(key)
        for target in graph[key]:
            indegree[target] -= 1
            if not indegree[target]:
                ready.append(target)
    if len(ordered) != len(graph):
        _reject(module, "worker dependencies and publication barriers form a cycle.")
    reachable = {}
    for key in reversed(ordered):
        reachable[key] = set(graph[key])
        for target in graph[key]:
            reachable[key].update(reachable[target])
    return reachable
