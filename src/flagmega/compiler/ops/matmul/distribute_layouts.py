# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul layouts."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations, product
from math import prod

from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidateContext
from flagmega.ir import SBP, DistributedType, IRType, Node, SBPSplit, VectorType, is_distributable, scale_split_units
from flagmega.ir.types.distributed_inference import tensor_of


def align_rhs_reduction_policy(
    lhs: DistributedType, rhs: DistributedType,
) -> DistributedType | None:
    """Pack the LHS logical K policy into RHS units without changing RHS N."""

    vector = rhs.tensor.dtype
    if (
        lhs.placement != rhs.placement
        or lhs.partial is not None or rhs.partial is not None
        or lhs.tensor.rank != 2 or rhs.tensor.rank != 2
        or not isinstance(vector, VectorType) or len(vector.lanes) != 3
    ):
        return None
    logical_k = lhs.axis_policies[1]
    k_policy = (
        scale_split_units(logical_k, 1, prod(vector.lanes[1:]))
        if isinstance(logical_k, SBPSplit) else logical_k
    )
    if k_policy is None:
        return None
    policies = (k_policy, rhs.axis_policies[1])
    if rhs.exclusive is not None and any(policy != SBP.broadcast() for policy in policies):
        return None
    if not is_distributable(rhs.tensor, policies, rhs.placement):
        return None
    return replace(rhs, axis_policies=policies)


def _operand_layouts(
    context: DistributedCandidateContext, input_index: int,
) -> tuple[DistributedType, ...]:
    tensor = tensor_of(
        context.module.node_map[context.source_call.inputs[input_index]].type
    )
    values = [
        value for value in context.available_input_types[input_index]
        if isinstance(value, DistributedType) and value.tensor == tensor
        and value.placement == context.placement and value.partial is None
    ]
    by_axis = []
    for axis, dimension in enumerate(tensor.shape):
        policies = [SBP.broadcast()]
        for count in range(1, context.placement.rank + 1):
            for axes in combinations(range(context.placement.rank), count):
                owners = prod(context.placement.hierarchy[a] for a in axes)
                if dimension.is_fixed and dimension.fixed_value < owners:
                    continue
                policies.extend(
                    context.split_candidates(
                        tensor, axis, axes, is_weight=(input_index > 0),
                    )
                )
        by_axis.append(tuple(dict.fromkeys(policies)))
    for policies in product(*by_axis):
        if is_distributable(tensor, policies, context.placement):
            values.append(DistributedType(tensor, policies, context.placement))
    return tuple(dict.fromkeys(values))


def _typed_inputs(types: tuple[IRType, ...]) -> tuple[Node, ...]:
    return tuple(
        Node(f"<packed_input_{i}>", "builtin.var", (), value)
        for i, value in enumerate(types)
    )
