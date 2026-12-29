# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared memory."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise

from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.producer import (
    _append_unique,
    _build_producer,
    _rewrite_consumer,
)
from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.walk import (
    _execution_order,
    _statement_shared_buffers,
    _statement_writes,
    _validate_structured_pipeline_placement,
)
from flagmega.errors import IRVerificationError
from flagmega.ir.tir import (
    KernelDispatch,
    KernelInvoke,
    PipelineHandoff,
    PipelineStage,
    PrimFunction,
    ProducerConsumerRegion,
    Sequential,
    iter_tir_children,
)
from flagmega.ir.tir.pipeline.transfer_pipeline_regions import _transfer_pipeline as _transfer_pipeline


@dataclass(frozen=True)
class _ByteRange:
    arena: tuple[str, str | None]
    start: int
    end: int


@dataclass(frozen=True)
class _Owner:
    statement: object
    stage: PipelineStage | None
    ranges: tuple[_ByteRange, ...]


def _lower_function(function: PrimFunction) -> PrimFunction:
    if _contains_region(function.body):
        raise IRVerificationError(
            f"PrimFunction @{function.name} already contains a producer/consumer region."
        )
    dispatches = _straight_line_dispatches(function.body, function.name)
    execution_order = _execution_order(function.body)
    pipeline_dispatches = tuple(
        dispatch for dispatch in dispatches if _transfer_pipeline(dispatch) is not None
    )
    if not pipeline_dispatches:
        return function

    stages = {
        id(dispatch): PipelineStage(
            f"{function.name}_transfer_stage_{index}", dispatch
        )
        for index, dispatch in enumerate(pipeline_dispatches)
    }
    owners = _shared_owners(execution_order, stages, function.name)
    drains, consumer_after, producer_before = _shared_synchronization(
        owners, function.name
    )
    _add_source_handoffs(
        execution_order,
        stages,
        consumer_after,
        producer_before,
        function.name,
    )
    consumer = _rewrite_consumer(
        function.body, stages, drains, consumer_after
    )
    producer = _build_producer(
        function.body, stages, drains, producer_before
    )
    region = ProducerConsumerRegion(
        producer,
        consumer,
    )
    return replace(function, body=Sequential((region,)))


def _straight_line_dispatches(
    body: Sequential, function_name: str
) -> tuple[KernelDispatch, ...]:
    _validate_structured_pipeline_placement(
        body,
        lambda dispatch: (
            isinstance(dispatch, KernelDispatch)
            and _transfer_pipeline(dispatch) is not None
        ),
        function_name,
        "PrimFunction",
    )
    return tuple(
        statement
        for statement in _execution_order(body)
        if isinstance(statement, KernelDispatch)
    )


def _contains_region(statement) -> bool:
    if isinstance(statement, ProducerConsumerRegion):
        return True
    return any(_contains_region(child) for child in iter_tir_children(statement))


def _shared_owners(
    execution_order: tuple[object, ...],
    stages: dict[int, PipelineStage],
    function_name: str,
) -> tuple[_Owner, ...]:
    owners = []
    for statement in execution_order:
        stage = stages.get(id(statement))
        pipeline = (
            _transfer_pipeline(statement)
            if isinstance(statement, KernelDispatch)
            else None
        )
        if stage is None:
            buffers = _statement_shared_buffers(statement)
        else:
            buffers = tuple(
                statement.shared_workspace_buffers[index]
                for index in pipeline.shared_workspace_indices
            )
            if not buffers:
                raise IRVerificationError(
                    f"Transfer-pipeline stage {stage.stage_id!r} in "
                    f"@{function_name} has no physical Shared workspace after Bufferize."
                )
        ranges = tuple(_fixed_shared_range(buffer, function_name) for buffer in buffers)
        if ranges:
            owners.append(_Owner(statement, stage, ranges))
    return tuple(owners)


def _fixed_shared_range(buffer, function_name: str) -> _ByteRange:
    physical = buffer.mem_span.buffer
    if physical.memory_space != "shared" or physical.function != function_name:
        raise IRVerificationError(
            f"Shared resource {buffer.name!r} in @{function_name} has no "
            "function-owned post-Bufferize MemSpan."
        )
    try:
        start = buffer.mem_span.absolute_start.fixed_value
        end = buffer.mem_span.absolute_end.fixed_value
    except ValueError as error:
        raise IRVerificationError(
            f"Shared resource {buffer.name!r} in @{function_name} has no fixed "
            "post-Bufferize byte range."
        ) from error
    if end <= start:
        raise IRVerificationError(
            f"Shared resource {buffer.name!r} in @{function_name} has empty "
            f"range [{start}, {end})."
        )
    return _ByteRange((physical.memory_space, physical.function), start, end)


def _shared_synchronization(
    owners: tuple[_Owner, ...], function_name: str, *, repeated: bool = False,
    staggered: bool = False,
):
    boundaries: dict[tuple[str, str | None], set[int]] = defaultdict(set)
    for owner in owners:
        for span in owner.ranges:
            boundaries[span.arena].update((span.start, span.end))
    segments = {
        arena: tuple(pairwise(sorted(values)))
        for arena, values in boundaries.items()
    }
    frontier: dict[tuple[tuple[str, str | None], int], int] = {}
    drains: set[str] = set()
    consumer_after: dict[int, list[PipelineHandoff]] = defaultdict(list)
    producer_before: dict[int, list[PipelineHandoff]] = defaultdict(list)
    handoffs: dict[tuple[int, int], PipelineHandoff] = {}

    # A loop body's owners repeat, so the last writer of an arena segment is
    # the predecessor of the body's first user on the next trip.  Walking the
    # sequence once leaves that pair unprotected: the next trip's producer
    # starts filling bytes the previous trip's consumer is still reading.
    # Running the sequence twice, keeping only the second pass's results,
    # seeds the frontier with the wrap-around predecessors.
    passes = (owners, owners) if repeated else (owners,)
    for index, sequence in enumerate(passes):
        final = index == len(passes) - 1
        if not final:
            # Dry run: establish the frontier the body inherits from the
            # previous trip, without recording its own synchronization.
            for owner_index, owner in enumerate(sequence):
                for span in owner.ranges:
                    for segment_index, (start, end) in enumerate(segments[span.arena]):
                        if span.start >= end or start >= span.end:
                            continue
                        frontier[(span.arena, segment_index)] = owner_index
            continue
        for owner_index, owner in enumerate(sequence):
            predecessors: dict[int, int] = {}
            for span in owner.ranges:
                for segment_index, (start, end) in enumerate(segments[span.arena]):
                    if span.start >= end or start >= span.end:
                        continue
                    key = (span.arena, segment_index)
                    predecessor = frontier.get(key)
                    # Within one execution an owner cannot race itself, but a
                    # repeated one does: the next execution refills the bytes
                    # this one is still reading, so it is its own predecessor
                    # across the boundary.
                    if predecessor is not None and (
                        predecessor != owner_index or repeated
                    ):
                        predecessors[predecessor] = min(
                            predecessors.get(predecessor, start), start
                        )
                    frontier[key] = owner_index
            for predecessor_index, offset in predecessors.items():
                predecessor = owners[predecessor_index]
                # A repeated function cannot use a drain for any arena
                # hazard.  One pipe instance serves every execution, so its
                # close sits after the loop, while `tle.pipe.drain` needs
                # that close in the same async task and in both tasks at
                # once -- so the drain gets hoisted out and stops protecting
                # the reuse it was created for.  A handoff is a per-execution
                # commit/wait/release triple, which is the right shape.  A
                # wrap-around pair additionally depends on the previous
                # execution, so it is primed before the loop.
                wrapped = repeated and predecessor_index >= owner_index
                if predecessor.stage is not None and not repeated and (
                    not staggered or owner.stage is None or (
                        predecessor_index + 1 == owner_index
                        and isinstance(predecessor.statement, KernelInvoke)
                        and isinstance(owner.statement, KernelInvoke)
                    )
                ):
                    drains.add(predecessor.stage.stage_id)
                elif owner.stage is not None:
                    pair = (predecessor_index, owner_index)
                    handoff = handoffs.setdefault(
                        pair,
                        PipelineHandoff(
                            f"{function_name}_shared_handoff_{len(handoffs)}_at_{offset}",
                            wrap_around=wrapped,
                        ),
                    )
                    _append_unique(consumer_after[id(predecessor.statement)], handoff)
                    _append_unique(producer_before[id(owner.statement)], handoff)
    return drains, consumer_after, producer_before


def _add_source_handoffs(
    execution_order,
    stages,
    consumer_after,
    producer_before,
    function_name,
) -> None:
    handoff_index = sum(len(values) for values in consumer_after.values())
    for index, statement in enumerate(execution_order):
        stage = stages.get(id(statement))
        dispatch = statement if isinstance(statement, KernelDispatch) else None
        if stage is None:
            continue
        pipeline = _transfer_pipeline(dispatch)
        sources = {
            dispatch.arguments[source_index]
            for source_index in pipeline.read_argument_indices
        }
        # Resolve each source separately. A set-level intersection says only
        # that *some* source is written here, so stopping at the first hit
        # leaves every source whose writer sits further back unresolved -- and
        # an ordinary (unsynchronized) write to one of those is exactly the
        # violation below, silently unreported. Scanning backwards per source
        # keeps the nearest writer of each, which is the one that determines
        # that source's readiness.
        release_index = None
        for source in sorted(sources):
            for offset in reversed(range(index)):
                predecessor = execution_order[offset]
                if source not in _statement_writes(predecessor):
                    continue
                if stages.get(id(predecessor)) is None:
                    raise IRVerificationError(
                        f"Transfer-pipeline stage {stage.stage_id!r} in "
                        f"@{function_name} reads a source after an ordinary "
                        "write; a first-class block barrier is required "
                        "before task handoff."
                    )
                # One edge orders them all: the consumer body is straight-line,
                # so a commit after the latest stage predecessor already
                # implies every earlier one has run. A handoff is a real
                # mbarrier rendezvous, so emitting one per intersecting source
                # would add redundant waits carrying no extra ordering.
                release_index = (
                    offset if release_index is None
                    else max(release_index, offset)
                )
                break
        if release_index is not None:
            handoff = PipelineHandoff(
                f"{function_name}_source_handoff_{handoff_index}"
            )
            handoff_index += 1
            _append_unique(
                consumer_after[id(execution_order[release_index])], handoff
            )
            _append_unique(producer_before[id(dispatch)], handoff)
