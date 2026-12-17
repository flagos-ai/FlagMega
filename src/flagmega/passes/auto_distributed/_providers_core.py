# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared candidate construction, cost, and mesh helpers."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from math import prod

from flagmega.ir import (
    IRType,
    Node,
    Placement,
    RefType,
    TensorType,
    TupleType,
    get_definition,
)
from flagmega.ir.distributed_inference import (
    broadcast_ir_type,
    tensor_of,
)
from flagmega.passes.auto_distributed.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
)
from flagmega.passes.auto_distributed.inference_providers import memory_cost_factors


def _replicated(context: DistributedCandidateContext, cost: int) -> DistributedCandidate:
    node = context.source_call
    return DistributedCandidate(
        f"distribution.{node.id}.replicated",
        broadcast_ir_type(node.type, context.placement),
        tuple(
            broadcast_ir_type(context.module.node_map[value].type, context.placement)
            for value in node.inputs
        ),
        cost,
        "broadcast-replicated",
    )


def _tensor_bytes(value: IRType) -> int:
    tensor = tensor_of(value)
    if any(not dimension.is_fixed for dimension in tensor.shape):
        return 1 << 20
    return prod(dimension.fixed_value for dimension in tensor.shape) * tensor.dtype.itemsize


def _ir_type_bytes(value: IRType) -> int:
    if isinstance(value, RefType):
        return 0
    if isinstance(value, TupleType):
        return sum(_ir_type_bytes(field) for field in value.fields)
    return _tensor_bytes(value)


def _matmul_work(output: TensorType, value: TensorType) -> int:
    if any(not dimension.is_fixed for dimension in (*output.shape, *value.shape)):
        return 10_000_000
    output_lanes = getattr(output.dtype, "lane_count", 1)
    value_lanes = getattr(value.dtype, "lane_count", 1)
    elements = prod(dimension.fixed_value for dimension in output.shape) * output_lanes
    reduction = value.shape[-1].fixed_value * value_lanes
    return min(elements * reduction, 2_000_000_000)


def _mesh_axis_combinations(placement: Placement) -> tuple[tuple[int, ...], ...]:
    """Match nncase's non-empty placement-axis combination enumeration."""

    return tuple(
        axes
        for count in range(1, placement.rank + 1)
        for axes in combinations(range(placement.rank), count)
        if _shard_count(placement, axes) > 1
    )


def _shard_count(placement: Placement, hierarchy_axes: tuple[int, ...]) -> int:
    return prod(placement.hierarchy[axis] for axis in hierarchy_axes)


def _can_split(
    hierarchy_axes: tuple[int, ...],
    placement: Placement,
    *tensor_axes: tuple[TensorType, int],
) -> bool:
    divisor = _shard_count(placement, hierarchy_axes)
    return all(_axis_divides(tensor, tensor_axis, divisor) for tensor, tensor_axis in tensor_axes)


def _candidate_id(
    node_id: str,
    kind: str,
    hierarchy_axes: tuple[int, ...],
    placement: Placement,
) -> str:
    if placement.rank == 1:
        return f"distribution.{node_id}.{kind}"
    axes = "_".join(str(axis) for axis in hierarchy_axes)
    return f"distribution.{node_id}.axes_{axes}.{kind}"


def _cost_candidate(context, candidate, *, evidence=(), preserve_unit_heuristic=False):
    node = context.source_call
    definition = get_definition(node.op)
    inputs = tuple(Node(f"<cost-{index}>", "builtin.var", (), value, attrs={"name": f"arg{index}"})
                   for index, value in enumerate(candidate.input_types))
    attrs = node.attrs if candidate.target_attrs is None else candidate.target_attrs
    factors = definition.cost_factors(inputs, attrs, candidate.return_type)
    model = context.operation_cost_model
    reason = f"candidate-reason:{candidate.reason}"
    if factors is None:
        factors = memory_cost_factors(candidate.return_type, candidate.input_types)
        kind, identity = "heuristic", "flagmega.distributed-memory-estimate/v1"
        cost_evidence = ("local-input-output-traffic", "hierarchical-target-latency", reason)
    elif preserve_unit_heuristic and model.identity == "flagmega.target-op-cost.unit/v2":
        kind, identity = "heuristic", "flagmega.distributed-work/v1"
        cost_evidence = (reason,)
    else:
        kind, identity = "analytic", model.identity
        cost_evidence = ("op-definition-cost-factors", "hierarchical-target-latency", reason)
    return replace(
        candidate, operation_cost=model.get_latency(factors, candidate.return_type),
        objective_kind=kind, objective_model=identity, objective_evidence=(*cost_evidence, *evidence),
    )


def _axis_divides(tensor: TensorType, axis: int, divisor: int) -> bool:
    dimension = tensor.shape[axis]
    return not dimension.is_fixed or dimension.fixed_value % divisor == 0
