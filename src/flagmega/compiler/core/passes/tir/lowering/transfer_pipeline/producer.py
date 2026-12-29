# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Producer."""

from __future__ import annotations

from dataclasses import replace

from flagmega.compiler.core.passes.tir.lowering.transfer_pipeline.walk import (
    _descendants,
    _execution_occurrences,
    _statement_writes,
    _writes_transfer_source,
)
from flagmega.ir.tir import Barrier, For, PipelineDrain, PipelineHandoff, Sequential


def _append_unique(values: list[PipelineHandoff], value: PipelineHandoff) -> None:
    if value.handoff_id not in {item.handoff_id for item in values}:
        values.append(value)


def _rewrite_consumer(body, stages, drains, consumer_after) -> Sequential:
    fields = []
    for field in body.fields:
        if isinstance(field, Sequential):
            rewritten = _rewrite_consumer(field, stages, drains, consumer_after)
        elif isinstance(field, For):
            # A structured loop is mirrored on both sides of the region: the
            # pipe is built once at function scope and each iteration performs
            # one push/pop pair, so the loop keeps its consumer body here.
            rewritten = replace(field, body=_rewrite_consumer(
                field.body, stages, drains, consumer_after))
        else:
            rewritten = stages.get(id(field), field)
        fields.append(rewritten)
        stage = stages.get(id(field))
        if stage is not None and stage.stage_id in drains:
            fields.append(PipelineDrain(stage.stage_id, arena_reuse=True))
        fields.extend(consumer_after.get(id(field), ()))
    return replace(body, fields=tuple(fields))


def _producer_needs_source_barriers(execution_order, stages, source_spans) -> bool:
    """Retain partition acquire points only when a producer source can change.

    Include all writers, not only predecessors: a loop's trailing writer can
    precede the first transfer on its next trip. Physical subspans also cover
    aliases and arena reuse that logical binding names do not express.
    """
    sources = {
        source
        for statement in execution_order
        if id(statement) in stages
        for source in statement.transfer_sources
    }
    return any(
        _writes_transfer_source(sources, _statement_writes(statement), source_spans)
        for statement in execution_order
    )


def _source_publication_paths(
    body, execution_order, stages, source_spans, publication_indices, *, repeated
):
    """Use predecessor proof only where it covers the source lifetime.

    Current source requirements do not describe loop backedges. Keep the
    existing participation for repeated mutable functions and counted loops;
    pruning those needs a separate backedge proof. A later write in an acyclic
    schedule is not a predecessor of the earlier source read.
    """
    mutable = _producer_needs_source_barriers(execution_order, stages, source_spans)
    cyclic = repeated or any(isinstance(value, For) for value in _descendants(body))
    occurrences = _execution_occurrences(body)
    if mutable and cyclic:
        return frozenset(path for path, statement in occurrences
                         if isinstance(statement, Barrier))
    return frozenset(occurrences[index][0] for index in publication_indices)


def _build_producer(
    body, stages, drains, producer_before, *, keep_source_barriers=True,
    source_barrier_paths=None, path=(),
) -> Sequential:
    fields = []
    for index, field in enumerate(body.fields):
        field_path = (*path, index)
        fields.extend(producer_before.get(id(field), ()))
        stage = stages.get(id(field))
        if stage is not None:
            fields.append(stage)
            if stage.stage_id in drains:
                fields.append(PipelineDrain(stage.stage_id, arena_reuse=True))
            continue
        if isinstance(field, Barrier):
            # Producer global reads acquire the selected source-publication
            # scopes. Slot reuse remains guarded by unchanged drains/handoffs.
            # Legacy PrimFunctions retain their existing barrier membership.
            keep = (keep_source_barriers if source_barrier_paths is None
                    else field_path in source_barrier_paths)
            if keep:
                fields.append(field)
            continue
        if isinstance(field, Sequential):
            nested = _build_producer(
                field, stages, drains, producer_before,
                keep_source_barriers=keep_source_barriers,
                source_barrier_paths=source_barrier_paths, path=field_path,
            )
            if nested.fields:
                fields.append(nested)
        elif isinstance(field, For):
            # Mirror the loop so the producer issues its stages once per
            # iteration, matching the consumer's pops exactly.
            nested = _build_producer(
                field.body, stages, drains, producer_before,
                keep_source_barriers=keep_source_barriers,
                source_barrier_paths=source_barrier_paths, path=(*field_path, -1),
            )
            if nested.fields:
                fields.append(replace(field, body=nested))
    return replace(body, fields=tuple(fields))
