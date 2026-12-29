# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul candidates."""

from __future__ import annotations

from flagmega.compiler.core.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.compiler.core.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.compiler.core.passes.distributed.search.candidates import DistributedCandidate
from flagmega.ir import (
    SBP,
    DistributedType,
    Placement,
    SBPPartial,
    SBPSplit,
    TensorType,
    is_distributable,
    local_shape,
    scale_split_units,
)
from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_type


def _enumerate_local_matmul_candidates(
    mesh_interleaved,
    placement,
    context,
    output,
    output_n_lane,
    packed_n_lane,
    scalar_packed,
    weight,
    weight_n_axis,
    output_splits,
    original_inputs,
    value,
    values,
    node,
):
    if not mesh_interleaved:
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_policy in context.split_candidates(
                output,
                output.rank - 1,
                hierarchy_axes,
                purpose="output",
            ):
                weight_n_policy = (
                    scale_split_units(output_policy, output_n_lane, packed_n_lane)
                    if scalar_packed or output_n_lane != 1
                    else output_policy
                )
                if weight_n_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_n_axis] = weight_n_policy
                if not is_distributable(
                    weight, tuple(weight_policies), placement
                ):
                    continue
                output_splits.append(
                    (hierarchy_axes, output_policy, weight_n_policy)
                )

        for output_index, (
            hierarchy_axes,
            output_policy,
            weight_n_policy,
        ) in enumerate(output_splits):
            output_inputs = list(original_inputs)
            output_inputs[0] = broadcast_type(value, placement)
            weight_policies = [SBP.broadcast() for _ in weight.shape]
            weight_policies[weight_n_axis] = weight_n_policy
            output_inputs[1] = DistributedType(
                weight, tuple(weight_policies), placement
            )
            for index in range(2, len(output_inputs)):
                output_inputs[index] = broadcast_ir_type(
                    output_inputs[index], placement
                )
            output_type = DistributedType(
                output,
                tuple(
                    output_policy if axis == output.rank - 1 else SBP.broadcast()
                    for axis in range(output.rank)
                ),
                placement,
            )
            values.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{output_index}.output_split",
                    hierarchy_axes,
                    placement,
                ),
                output_type,
                tuple(output_inputs),
                0,
                "matmul-output-sbp",
            ))


def _enumerate_split_matmul_candidates(
    node,
    mesh_interleaved,
    value,
    output,
    placement,
    context,
    value_k_axis,
    packed_k_lane,
    output_splits,
    original_inputs,
    weight,
    weight_k_axis,
    weight_n_axis,
    values,
):
    if (
        node.op in {"math.matmul", "math.packed_dense_matmul"}
        and not mesh_interleaved
        and value.rank == 2
        and output.rank == 2
    ):
        # nncase permits a packed/logical MatMul to consume disjoint mesh
        # axes for output-N and reduction-K at the same time.  This is the
        # regular 2-D tensor-parallel form: the output remains split on one
        # hierarchy subset and partial-Sum on another.
        reduction_splits: list[tuple[tuple[int, ...], SBPSplit, SBPSplit]] = []
        for reduction_axes in _mesh_axis_combinations(placement):
            for input_k_policy in context.split_candidates(
                value,
                value_k_axis,
                reduction_axes,
                purpose="reduction",
            ):
                weight_k_policy = (
                    scale_split_units(input_k_policy, 1, packed_k_lane)
                    if node.op == "math.packed_dense_matmul"
                    else input_k_policy
                )
                if weight_k_policy is None:
                    continue
                reduction_splits.append(
                    (reduction_axes, input_k_policy, weight_k_policy)
                )
        for reduction_index, (
            reduction_axes,
            input_k_policy,
            weight_k_policy,
        ) in enumerate(reduction_splits):
            for output_index, (
                output_axes,
                output_policy,
                weight_n_policy,
            ) in enumerate(output_splits):
                if set(reduction_axes) & set(output_axes):
                    continue
                hybrid_inputs = list(original_inputs)
                input_policies = [SBP.broadcast() for _ in value.shape]
                input_policies[value_k_axis] = input_k_policy
                hybrid_inputs[0] = DistributedType(
                    value, tuple(input_policies), placement
                )
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_k_axis] = weight_k_policy
                weight_policies[weight_n_axis] = weight_n_policy
                hybrid_inputs[1] = DistributedType(
                    weight, tuple(weight_policies), placement)
                for index in range(2, len(hybrid_inputs)):
                    hybrid_inputs[index] = broadcast_ir_type(
                        hybrid_inputs[index], placement)
                output_policies = [SBP.broadcast() for _ in output.shape]
                output_policies[output.rank - 1] = output_policy
                hybrid_output = DistributedType(
                    output,
                    tuple(output_policies),
                    placement,
                    partial=SBPPartial(reduction_axes),
                )
                values.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        (
                            "output_"
                            + str(output_index)
                            + "_reduction_"
                            + str(reduction_index)
                        ),
                        tuple((*reduction_axes, *output_axes)),
                        placement,
                    ),
                    hybrid_output,
                    tuple(hybrid_inputs),
                    0,
                    "matmul-output-K-sbp-partial",
                ))


def _enumerate_partial_matmul_candidates(
    mesh_interleaved,
    value,
    weight,
    scalar_packed,
    placement,
    context,
    value_k_axis,
    node,
    packed_k_lane,
    weight_k_axis,
    original_inputs,
    output,
    values,
):
    if not mesh_interleaved and value.rank == 2 and (weight.rank == 2 or scalar_packed):
        reduction_splits = []
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for input_k_policy in context.split_candidates(
                value,
                value_k_axis,
                hierarchy_axes,
                purpose="reduction",
            ):
                if (
                    node.op in {
                        "math.block_scaled_matmul",
                        "math.packed_block_scaled_matmul",
                    }
                    and not _is_scale_group_aligned_reduction(
                        node,
                        value,
                        value_k_axis,
                        input_k_policy,
                        placement,
                    )
                ):
                    continue
                weight_k_policy = scale_split_units(
                    input_k_policy, 1, packed_k_lane
                )
                if weight_k_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in weight.shape]
                weight_policies[weight_k_axis] = weight_k_policy
                if not is_distributable(
                    weight, tuple(weight_policies), placement
                ):
                    continue
                reduction_splits.append(
                    (hierarchy_axes, input_k_policy, weight_k_policy)
                )
        for reduction_index, (
            hierarchy_axes,
            input_k_policy,
            weight_k_policy,
        ) in enumerate(reduction_splits):
            reduction_inputs = list(original_inputs)
            input_policies = [SBP.broadcast() for _ in value.shape]
            input_policies[value_k_axis] = input_k_policy
            reduction_inputs[0] = DistributedType(
                value, tuple(input_policies), placement
            )
            weight_policies = [SBP.broadcast() for _ in weight.shape]
            weight_policies[weight_k_axis] = weight_k_policy
            reduction_inputs[1] = DistributedType(
                weight, tuple(weight_policies), placement
            )
            for index in range(2, len(reduction_inputs)):
                reduction_inputs[index] = broadcast_ir_type(
                    reduction_inputs[index], placement)
            partial = DistributedType(
                output,
                tuple(SBP.broadcast() for _ in output.shape),
                placement,
                partial=SBPPartial(hierarchy_axes),
            )
            values.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{reduction_index}.reduction_split",
                    hierarchy_axes,
                    placement,
                ),
                partial,
                tuple(reduction_inputs),
                0,
                "matmul-K-sbp-partial",
            ))


def _is_scale_group_aligned_reduction(
    node,
    value: TensorType,
    value_k_axis: int,
    split: SBPSplit,
    placement: Placement,
) -> bool:
    """Apply nncase's legality rule for dynamic block-FP8 K sharding."""

    if not split.is_contiguous:
        return False
    policies = [SBP.broadcast() for _ in value.shape]
    policies[value_k_axis] = split
    distributed = DistributedType(value, tuple(policies), placement)
    local_k = local_shape(distributed)[value_k_axis]
    if not local_k.is_fixed:
        return False
    scalar_k = local_k.fixed_value * getattr(value.dtype, "lane_count", 1)
    block_k = int(node.attrs.get("weight_block_k", 0))
    return block_k > 0 and scalar_k % block_k == 0
