# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv layouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.ir import (
    SBP,
    BlockCyclicSplit,
    ContiguousSplit,
    DistributedType,
    IRType,
    NoneType,
    Placement,
    SBPSplit,
    TupleType,
    local_tensor_type,
)
from flagmega.ir.schemas.partial_materialization import can_materialize_packed_qkv
from flagmega.ir.types.distributed_inference import broadcast_type, tensor_of
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.core import _tensor_bytes as _tensor_bytes
from flagmega.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
    DistributedCandidateTuple,
)


def _packed_qkv_local_shape_cost(
    input_type: IRType,
    output_type: TupleType,
    local_mac_work: int,
) -> int:
    """Rank equal-work packed QKV plans by their regular local K/N shape.

    A scalar-MAC count alone cannot distinguish split-N from orthogonal
    split-K/split-N plans: both divide the same global work by the same owner
    count.  Each of the three projections must nevertheless traverse its
    local K and N domains.  ``abs(K - N)`` is a target-independent lower-order
    imbalance term which prefers useful two-dimensional local work without
    encoding an accelerator tile, model shape, or calibrated latency.

    Partial materialization remains a separate analytic edge cost in the
    combine provider, so the global solver selects the hybrid only when this
    shape advantage pays for its actual collective boundary.
    """

    local_input = (
        local_tensor_type(input_type)
        if isinstance(input_type, DistributedType)
        else tensor_of(input_type)
    )
    local_outputs = tuple(
        local_tensor_type(field)
        if isinstance(field, DistributedType)
        else tensor_of(field)
        for field in output_type.fields
    )
    if (
        not local_input.shape
        or not local_input.shape[-1].is_fixed
        or any(not output.shape or not output.shape[-1].is_fixed for output in local_outputs)
    ):
        return min(local_mac_work, 2_000_000_000)
    local_k = (
        local_input.shape[-1].fixed_value
        * getattr(local_input.dtype, "lane_count", 1)
    )
    local_ns = tuple(
        output.shape[-1].fixed_value * getattr(output.dtype, "lane_count", 1)
        for output in local_outputs
    )
    imbalance = sum(abs(local_k - local_n) for local_n in local_ns)
    return min(local_mac_work + imbalance, 2_000_000_000)


_PACKED_QKV_OBJECTIVE = {
    "objective_kind":
    "heuristic",
    "objective_model":
    "flagmega.packed-qkv-local-shape-balance/v1",
    "objective_evidence": (
        "local-scalar-macs",
        "local-k-n-imbalance",
        "combine-communication-accounted-separately",
        "target-and-model-independent",
    ),
}


def _target_qkv_cost(context, candidate):
    return _cost_candidate(context, candidate, evidence=("coupled-qkv-work",))


class PackedQKVParallelLinearCombineCandidateProvider(
    DistributedCandidateProviderBase
):
    """Materialize all three Q/K/V partials through one collective boundary."""

    op_names = frozenset({"ftt.packed_qkv_parallel_linear_combine"})
    allows_partial_inputs = True
    is_exhaustive = True

    def get_return_candidate_types(self, context, default_return_types):
        values = dict.fromkeys(c.return_type for c in self.get_candidates(context))
        for output_type in default_return_types:
            if self._candidates_for_return(context, output_type):
                values[output_type] = None
        return tuple(values)

    def _candidates_for_return(self, context, output_type):
        key = (id(self), output_type)
        cached = context._candidate_snapshots.get(key)
        if cached is not None and cached[0] is self:
            return cached[1]
        if len(context.available_input_types) != 1:
            return ()
        candidates = tuple(candidate for source in dict.fromkeys(context.available_input_types[0])
                           if (candidate := self._candidate(context, source, output_type)) is not None)
        context._candidate_snapshots[key] = (self, candidates)
        return candidates

    def try_get_input_type_tuples(self, context, return_type):
        return tuple(DistributedCandidateTuple(c.input_types, c.reason)
                     for c in self._candidates_for_return(context, return_type))

    def create_candidate(self, context, return_type, inputs):
        return next(c for c in self._candidates_for_return(context, return_type)
                    if c.input_types == inputs.input_types and c.reason == inputs.reason)

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        if len(context.available_input_types) != 1:
            return ()
        return tuple(candidate for source in dict.fromkeys(context.available_input_types[0])
                     if (candidate := self._candidate(context, source, _packed_qkv_materialized_type(source)))
                     is not None)

    def _candidate(self, context, input_type, output_type):
        node = context.source_call
        expected = node.attrs.get("output_type")
        if (
            output_type is None
            or not _same_tuple_tensors(output_type, expected)
            or not can_materialize_packed_qkv(input_type, output_type)
        ):
            return None
        communication = _packed_qkv_combine_cost(
            input_type, output_type, context.reshard_cost_model.grid_synchronization_cost,
        )
        candidate = DistributedCandidate(
            distributed_candidate_id(node.id, "packed-qkv-combine-sbp", output_type, (input_type,)),
            output_type, (input_type,), min(communication, 2_000_000_000),
            "packed-qkv-combine-sbp", target_op=node.op,
            objective_kind="analytic", objective_model="flagmega.packed-qkv-combine-distribution/v2",
            objective_evidence=("coupled-three-field-sum-partial-materialization", "local-output-by-partial-fan-in"),
            target_attrs={"output_type": output_type},
        )
        return _target_qkv_cost(context, candidate)

    def create_candidate_attrs(
        self,
        context: DistributedCandidateContext,
        return_type: IRType,
    ) -> Mapping[str, object]:
        del context
        return {"output_type": return_type}


def _packed_qkv_materialized_type(value: IRType) -> TupleType | None:
    if not isinstance(value, TupleType) or len(value.fields) != 3:
        return None
    if all(not isinstance(field, DistributedType) for field in value.fields):
        return value
    if not all(isinstance(field, DistributedType) for field in value.fields):
        return None
    return TupleType(tuple(replace(field, partial=None) for field in value.fields))


def _packed_qkv_combine_cost(
    input_type: TupleType,
    output_type: TupleType,
    grid_synchronization_cost: int,
) -> int:
    """Port nncase's local-state read/write cost for QKV partial reduction."""

    if input_type == output_type:
        return 0
    total = 0
    for input_field, output_field in zip(input_type.fields, output_type.fields, strict=True):
        if (
            not isinstance(input_field, DistributedType)
            or not isinstance(output_field, DistributedType)
            or input_field.partial is None
        ):
            return 2_000_000_000
        local_bytes = _tensor_bytes(local_tensor_type(output_field))
        fan_in = _shard_count(input_field.placement, input_field.partial.axes)
        total = min(
            total + local_bytes * fan_in + local_bytes,
            2_000_000_000,
        )
    return min(total + grid_synchronization_cost, 2_000_000_000)


def _same_tuple_tensors(lhs: IRType, rhs: IRType) -> bool:
    if not isinstance(lhs, TupleType) or not isinstance(rhs, TupleType):
        return False
    if len(lhs.fields) != len(rhs.fields):
        return False
    return all(
        tensor_of(left) == tensor_of(right)
        for left, right in zip(lhs.fields, rhs.fields, strict=True)
    )


def _qkv_tail_types(
    tails: tuple[IRType, ...],
    placement: Placement,
    *,
    output_policies: tuple[SBP, SBP, SBP],
    partial: bool,
) -> tuple[IRType, ...]:
    values: list[IRType] = []
    for index, value in enumerate(tails):
        if isinstance(value, NoneType):
            values.append(value)
            continue
        tensor = tensor_of(value)
        if index < 3:
            if partial:
                raise ValueError("Partial packed-QKV candidates cannot carry biases.")
            values.append(DistributedType(
                tensor, (output_policies[index],), placement
            ))
        else:
            values.append(broadcast_type(tensor, placement))
    return tuple(values)


def _have_coupled_qkv_output_policies(
    policies: tuple[SBPSplit, SBPSplit, SBPSplit],
) -> bool:
    """Match nncase's coupling rule without forcing equal block sizes.

    Q, K, and V may have different logical extents.  Their block-cyclic
    policies are coupled when they traverse the same placement stages; each
    field may choose its own block size.  Contiguous policies have no such
    indirection and therefore must be identical.
    """

    reference = policies[0]
    return all(
        len(policy.stages) == len(reference.stages)
        and all(
            left.hierarchy_axes == right.hierarchy_axes
            and (
                isinstance(left.distribution, BlockCyclicSplit)
                and isinstance(right.distribution, BlockCyclicSplit)
                or isinstance(left.distribution, ContiguousSplit)
                and isinstance(right.distribution, ContiguousSplit)
                and left.distribution == right.distribution
            )
            for left, right in zip(policy.stages, reference.stages, strict=True)
        )
        for policy in policies[1:]
    )
