# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selection state."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.compiler.core.passes.distributed.search.search import SearchResult
from flagmega.errors import IRVerificationError
from flagmega.ir import Candidate, DistributedType, IRType, SelectionPoint, SelectionRecord


def _type_summary(value: IRType) -> str:
    if isinstance(value, DistributedType):
        policies = ",".join(str(policy) for policy in value.axis_policies)
        partial = "" if value.partial is None else f";partial={value.partial}"
        return f"Dist({value.placement};{policies}{partial})"
    return type(value).__name__


def _candidate_layouts(point: SelectionPoint):
    return tuple(
        (
            candidate.id,
            candidate.parameters.get("return_type"),
            candidate.parameters.get("target_op"),
            candidate.parameters.get("placement"),
        )
        for candidate in point.candidates
    )


def distribution_selection_buckets(graph):
    """Return the decisions that must survive proposal and application."""
    return (
        bucket for bucket in graph.buckets
        if bucket.executable and (len(bucket.candidates) > 1 or (
            len(bucket.candidates) == 1
            and graph.module.node_map[bucket.node_id].metadata.get("record_distribution_selection") is True
        ))
    )


def distribution_selection_state(
    result: SearchResult,
    *,
    policy: str,
    proposal_points: Mapping[str, SelectionPoint] | None = None,
    proposal_records: Mapping[str, SelectionRecord] | None = None,
) -> tuple[tuple[SelectionPoint, ...], tuple[SelectionRecord, ...]]:
    """Describe globally solved distribution choices as editable IR state."""

    prior_points = dict(proposal_points or {})
    prior_records = dict(proposal_records or {})
    points: list[SelectionPoint] = []
    records: list[SelectionRecord] = []
    for bucket in distribution_selection_buckets(result.graph):
        source = result.graph.module.node_map[bucket.node_id]
        selected = result.selected[bucket.node_id]
        point_id = f"distribution.{bucket.node_id}"
        generated = SelectionPoint(
            id=point_id,
            kind="distribution",
            candidates=tuple(
                Candidate(
                    candidate.id,
                    {
                        "return_type": _type_summary(candidate.return_type),
                        "reason": candidate.reason,
                        "target_op": candidate.target_op
                        or source.op,
                        "placement": str(candidate.return_type.placement
                                         if isinstance(candidate.return_type, DistributedType)
                                         else result.graph.placement),
                    },
                    {
                        "objective": {
                            "value": candidate.operation_cost,
                            "kind": candidate.objective_kind,
                            "model": candidate.objective_model,
                            "evidence": candidate.objective_evidence,
                        },
                    },
                )
                for candidate in bucket.candidates
            ),
            default_candidate=selected.id,
            owner=bucket.node_id,
        )
        point = prior_points.get(point_id, generated)
        if (
            point.kind != "distribution"
            or point.owner != bucket.node_id
            or not any(candidate.id == point.default_candidate for candidate in generated.candidates)
            or _candidate_layouts(point) != _candidate_layouts(generated)
        ):
            raise IRVerificationError(
                f"AutoDistributed proposal {point_id!r} no longer matches the "
                "reconstructed candidate graph.",
                stage=result.graph.module.stage,
                node_id=bucket.node_id,
            )
        record = prior_records.get(point_id)
        if record is None:
            record = SelectionRecord(
                point_id=point.id,
                candidate_id=selected.id,
                origin="ortools-cp-sat",
                policy=policy,
                rationale=selected.reason,
                evidence=(
                    "AutoDistributed/Costs/Pick.txt",
                    *selected.objective_evidence,
                ),
            )
        elif record.candidate_id != selected.id:
            raise IRVerificationError(
                f"AutoDistributed selection {point_id!r} does not match the "
                "constrained solver result.",
                stage=result.graph.module.stage,
                node_id=bucket.node_id,
            )
        points.append(replace(generated, default_candidate=point.default_candidate))
        records.append(record)
    return tuple(points), tuple(records)
