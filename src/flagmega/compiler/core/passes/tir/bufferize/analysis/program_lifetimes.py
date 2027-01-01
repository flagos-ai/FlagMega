# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Conservative SSA intervals for memory touched by concurrent programs."""

from flagmega.errors import IRVerificationError
from flagmega.ir.schemas.program_order import module_stream_schedule, program_ancestors
from flagmega.ir.schemas.states.speculative_verify import (
    compact_nvfp4_shared_expert_regions,
    compact_shared_expert_regions,
)


def _stream_schedule_use_ends(module, nodes) -> dict[str, int]:
    """Extend lifetimes via enforced happens-before closure on StreamSchedule.

    Any node ``v`` not guaranteed to execute strictly after ``u`` (via explicit
    ``depends_on`` or sequential same-lane ordering) may overlap ``u`` or any
    value live across ``u``. Extending ``use_ends[u]`` through the maximum
    topological index of all unordered nodes ``v`` gives inclusive interval
    allocation a sound non-aliasing proof identical to ``program_ancestors``.
    """
    schedule = module_stream_schedule(module)
    if schedule is None or schedule.stream_count <= 1:
        return {}
    indexes = {node.id: index for index, node in enumerate(nodes)}
    scheduled = [entry for entry in schedule.entries if entry.node_id in indexes]
    if len(scheduled) <= 1:
        return {}
    sched_ids = {entry.node_id for entry in scheduled}
    parents: dict[str, set[str]] = {entry.node_id: set() for entry in scheduled}
    by_lane: dict[tuple[str, str, int], list[object]] = {}
    for entry in scheduled:
        for dep in entry.depends_on:
            if dep in sched_ids:
                parents[entry.node_id].add(dep)
        by_lane.setdefault((entry.device_domain, entry.queue_kind.value, entry.stream_index), []).append(entry)

    eps = 1e-6
    for lane_entries in by_lane.values():
        ordered = sorted(lane_entries, key=lambda e: (e.start_us, e.end_us, indexes[e.node_id]))
        for prev, curr in zip(ordered, ordered[1:], strict=False):
            if prev.end_us <= curr.start_us + eps:
                parents[curr.node_id].add(prev.node_id)

    ancestors: dict[str, frozenset[str]] = {}
    visiting: set[str] = set()

    def _anc(nid: str) -> frozenset[str]:
        if nid in ancestors:
            return ancestors[nid]
        if nid in visiting:
            raise IRVerificationError(f"StreamSchedule happens-before cycle through {nid!r}.", stage=module.stage)
        visiting.add(nid)
        acc = set(parents[nid])
        for p in parents[nid]:
            acc.update(_anc(p))
        visiting.remove(nid)
        ancestors[nid] = frozenset(acc)
        return ancestors[nid]

    for nid in sched_ids:
        _anc(nid)

    ends: dict[str, int] = {}
    for nid in sched_ids:
        max_unordered = max(
            (indexes[other] for other in sched_ids if other != nid and nid not in ancestors[other]),
            default=-1,
        )
        if max_unordered > indexes[nid]:
            ends[nid] = max_unordered
    return ends


def _async_staging_use_ends(module, nodes) -> dict[str, int]:
    """Extend async staging ops through the completion/join site consuming their handle.

    An asynchronous staging kernel (such as ``mem.bank_stage_async``) may run
    on a secondary stream concurrently with subsequent stream-0 operations
    until the consumer that joins its completion handle executes. Keeping its
    inputs and workspaces live until that consumer prevents the buffer planner
    from reusing its input storage (e.g. ``miss_offsets``) while the async
    staging kernel is still reading it.
    """
    from flagmega.ir.tir.kernels.kernel_dispatch import kernel_dispatch_for_call

    indexes = {node.id: index for index, node in enumerate(nodes)}
    users: dict[str, list[str]] = {}
    for node in nodes:
        for inp in node.inputs:
            if inp in indexes:
                users.setdefault(inp, []).append(node.id)
    ends: dict[str, int] = {}
    for index, node in enumerate(nodes):
        if node.op not in {"tir.call", "tir.kernel"}:
            continue
        dispatch = kernel_dispatch_for_call(module, node)
        if dispatch is None or dispatch.semantic_op != "mem.bank_stage_async":
            continue
        # Walk direct consumers (and any forwarding/wait wrappers) to find the join point.
        seen: set[str] = {node.id}
        stack = list(users.get(node.id, ()))
        max_end = index
        while stack:
            uid = stack.pop()
            if uid in seen:
                continue
            seen.add(uid)
            max_end = max(max_end, indexes[uid])
            unode = nodes[indexes[uid]]
            if unode.op in {"builtin.get_item", "builtin.tuple", "mem.bank_wait"}:
                stack.extend(users.get(uid, ()))
            elif unode.op in {"tir.call", "tir.kernel"}:
                udisp = kernel_dispatch_for_call(module, unode)
                if udisp is not None and udisp.semantic_op == "mem.bank_wait":
                    stack.extend(users.get(uid, ()))
        if max_end > index:
            ends[node.id] = max_end
    return ends


def program_use_ends(module, function, nodes):
    """Extend each call through every program not ordered after its completion.

    The supplied order is topological, but unrelated programs can execute in
    either order. If an allocation touched by P ends before a later allocation
    begins in Q, Q must follow P. Otherwise Q's last call contributes to P's
    interval and prevents those addresses from overlapping. Taking the maximum
    over *all* readers/writers gives ordinary inclusive interval allocation a
    sound interference proof without keeping every allocation to function end.

    Same-program calls retain their sequential order. This projection may be
    conservative within grouped programs; it never adds an execution edge.
    """
    programs = module.metadata.get("kernel_program_partition")
    ancestors = program_ancestors(programs)
    if function.name != module.entry or ancestors is None:
        ends = _stream_schedule_use_ends(module, nodes) if function.name == module.entry else {}
        for nid, end in _async_staging_use_ends(module, nodes).items():
            ends[nid] = max(ends.get(nid, -1), end)
        regions = compact_shared_expert_regions(module, nodes)
        if regions:
            indexes = {node.id: index for index, node in enumerate(nodes)}
            for router, routing, shared, routed, _ in regions:
                # Scratch and inputs in either branch can remain live until
                # both branches reach the residual consumer.
                for call in (router, routing, *shared, routed):
                    ends[call] = max(ends.get(call, -1), indexes[routed])
        nvfp4_regions = compact_nvfp4_shared_expert_regions(module, nodes)
        if nvfp4_regions:
            indexes = {node.id: index for index, node in enumerate(nodes)}
            for region in nvfp4_regions:
                join = indexes[region[-1]]
                for call in region[2:-1]:
                    ends[call] = max(ends.get(call, -1), join)
        return ends
    indexes = {node.id: index for index, node in enumerate(nodes)}
    by_call, ends, flat = {}, {}, []
    for program in programs:
        calls = program.get("calls")
        if not isinstance(calls, (tuple, list)) or not calls:
            raise IRVerificationError(
                "Concurrent program lifetimes require non-empty call partitions.", stage=module.stage
            )
        for call in calls:
            if call not in indexes or call in by_call:
                raise IRVerificationError(
                    "Concurrent program lifetimes require unique actual entry call ids before allocation.",
                    stage=module.stage,
                )
            by_call[call] = program["symbol"]
            flat.append(indexes[call])
        ends[program["symbol"]] = max(indexes[call] for call in calls)
    if flat != sorted(flat) or any(node.op in {"tir.call", "builtin.call", "tir.kernel"}
                                  and node.id not in by_call for node in nodes):
        raise IRVerificationError(
            "Concurrent program lifetimes must cover all actual entry calls in original order before allocation.",
            stage=module.stage)
    unordered_ends = {
        symbol: max((end for other, end in ends.items()
                     if other != symbol and symbol not in ancestors[other]), default=-1)
        for symbol in ancestors
    }
    return {call: max(indexes[call], unordered_ends[symbol]) for call, symbol in by_call.items()}


__all__ = ["program_use_ends"]
