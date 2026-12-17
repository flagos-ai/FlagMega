# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for matrix products and gated projections."""

from __future__ import annotations

from flagmega.ir import (
    SBP,
    DistributedType,
    Placement,
    SBPPartial,
    SBPSplit,
    TensorType,
    VectorType,
    is_distributable,
    local_shape,
    scale_split_units,
)
from flagmega.ir.distributed_inference import (
    broadcast_ir_type,
    broadcast_type,
    split_type,
    tensor_of,
)
from flagmega.ir.ops.math.matmul import SPLIT_K4_REDUCTION_ORDER
from flagmega.ir.ops.tensors._k_major import parse_k_major_layout
from flagmega.passes.auto_distributed._providers_core import (
    _candidate_id as _candidate_id,
)
from flagmega.passes.auto_distributed._providers_core import (
    _cost_candidate as _cost_candidate,
)
from flagmega.passes.auto_distributed._providers_core import (
    _mesh_axis_combinations as _mesh_axis_combinations,
)
from flagmega.passes.auto_distributed._providers_core import (
    _replicated as _replicated,
)
from flagmega.passes.auto_distributed._providers_core import (
    _shard_count as _shard_count,
)
from flagmega.passes.auto_distributed.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


class MatMulCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({
        "math.block_scaled_matmul",
        "math.packed_block_scaled_matmul",
        "math.packed_dense_matmul",
        "math.matmul",
        "math.vectorized_matmul",
    })
    allows_partial_inputs = True
    is_exhaustive = True

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        value = tensor_of(module.node_map[node.inputs[0]].type)
        weight = tensor_of(module.node_map[node.inputs[1]].type)
        output = tensor_of(node.type)
        placement = context.placement
        original_inputs = tuple(module.node_map[value_id].type for value_id in node.inputs)

        logical = node.op in ("math.matmul", "math.vectorized_matmul")
        transpose_a = bool(node.attrs.get("transpose_a", False)) if logical else False
        transpose_b = bool(node.attrs.get("transpose_b", False)) if logical else True
        value_k_axis = 0 if transpose_a else 1
        scalar_packed = node.op == "math.packed_dense_matmul"
        packed_layout = (
            str(node.attrs.get("packed_layout"))
            if scalar_packed else None
        )
        packed_n_lane = 1
        packed_k_lane = 1
        mesh_interleaved = False
        if packed_layout is not None:
            packed_n_lane, packed_k_lane, mesh_interleaved = parse_k_major_layout(
                packed_layout
            )
        elif (
            node.op == "math.packed_block_scaled_matmul"
            and isinstance(weight.dtype, VectorType)
        ):
            packed_k_lane = weight.dtype.lane_count
        output_n_lane = (getattr(output.dtype, "lane_count", 1)
                         if node.op in {"math.block_scaled_matmul", "math.packed_block_scaled_matmul"} else 1)
        if scalar_packed:
            # [K/KLane,N/NLane,payload...]: only the physical N-group axis maps to an
            # independently materializable output split.
            weight_n_axis = 2 if mesh_interleaved else 1
            weight_k_axis = 0
        else:
            weight_n_axis = 0 if transpose_b else 1
            weight_k_axis = 1 if transpose_b else 0
        values = [_replicated(context, 0)]

        if node.op == "math.vectorized_matmul":
            m = value.shape[1 if transpose_a else 0]
            if (not m.is_fixed or m.fixed_value <= 1
                    or tuple(node.attrs["rhs_axes"]) not in ((), (weight_n_axis,))
                    or tuple(node.attrs["output_axes"]) not in ((), (1,))
                    or getattr(weight.dtype, "lane_count", 1) != getattr(output.dtype, "lane_count", 1)
                    or weight.shape[weight_n_axis] != output.shape[-1]):
                return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)

        output_splits: list[tuple[tuple[int, ...], SBPSplit, SBPSplit]] = []
        _enumerate_local_matmul_candidates(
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
        )

        if node.op == "math.vectorized_matmul":
            # Logical vectorized GEMM only exposes materialized output-N
            # splits. Its operands keep the complete reduction axis.
            return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)

        if mesh_interleaved:
            for hierarchy_axes in _mesh_axis_combinations(placement):
                if (
                    not weight.shape[weight_n_axis].is_fixed
                    or weight.shape[weight_n_axis].fixed_value
                    != _shard_count(placement, hierarchy_axes)
                ):
                    continue
                output_inputs = list(original_inputs)
                output_inputs[0] = broadcast_type(value, placement)
                output_inputs[1] = split_type(
                    weight, weight_n_axis, placement, hierarchy_axes)
                output_type = split_type(
                    output,
                    output.rank - 1,
                    placement,
                    hierarchy_axes,
                    block_size=packed_n_lane,
                )
                values.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"mesh_interleaved_n{packed_n_lane}_output_split",
                        hierarchy_axes,
                        placement,
                    ),
                    output_type,
                    tuple(output_inputs),
                    0,
                    "matmul-mesh-interleaved-output-sbp",
                ))

        _enumerate_split_matmul_candidates(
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
        )
        _enumerate_partial_matmul_candidates(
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
        )
        if node.attrs.get("reduction_order", "relaxed") in ("mma_k16", SPLIT_K4_REDUCTION_ORDER):
            # Independent M/N work preserves an ordered K accumulator;
            # independently completed K sums change its rounding order.
            values = [candidate for candidate in values
                      if candidate.input_types[0].axis_policies[value_k_axis] == SBP.broadcast()]
        return tuple(_cost_candidate(context, candidate, preserve_unit_heuristic=True) for candidate in values)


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


class MatMulGluCandidateProvider(DistributedCandidateProviderBase):
    op_names = frozenset({
        "nn.dense_matmul_glu",
        "nn.packed_dense_matmul_glu",
        "nn.matmul_glu",
        "nn.packed_matmul_glu",
        "nn.swiglu_block_scaled_matmul",
    })
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        replicated = _replicated(context, 0)
        if node.op == "nn.swiglu_block_scaled_matmul":
            # The Triton renderer requires a dense output row of logical width.
            return (_cost_candidate(context, replicated),)
        module = context.module
        value = tensor_of(module.node_map[node.inputs[0]].type)
        output = tensor_of(node.type)
        placement = context.placement
        original_inputs = [module.node_map[value_id].type for value_id in node.inputs]
        gate = tensor_of(original_inputs[1])
        up = tensor_of(original_inputs[2])
        weight_n_axis = 1 if node.op == "nn.packed_dense_matmul_glu" else 0
        n_lane = (
            parse_k_major_layout(str(node.attrs["packed_layout"]))[0]
            if node.op == "nn.packed_dense_matmul_glu"
            else 1
        )
        values = [replicated]
        split_index = 0
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_policy in context.split_candidates(
                output,
                output.rank - 1,
                hierarchy_axes,
                purpose="output",
            ):
                weight_n_policy = scale_split_units(output_policy, 1, n_lane)
                if weight_n_policy is None:
                    continue
                weight_policies = [SBP.broadcast() for _ in gate.shape]
                weight_policies[weight_n_axis] = weight_n_policy
                if not is_distributable(gate, tuple(weight_policies), placement):
                    continue
                inputs = list(original_inputs)
                inputs[0] = broadcast_type(value, placement)
                inputs[1] = DistributedType(
                    gate, tuple(weight_policies), placement
                )
                inputs[2] = DistributedType(
                    up, tuple(weight_policies), placement
                )
                for index in range(3, len(inputs)):
                    inputs[index] = broadcast_type(
                        tensor_of(inputs[index]), placement
                    )
                output_policies = [SBP.broadcast() for _ in output.shape]
                output_policies[output.rank - 1] = output_policy
                values.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"variant_{split_index}.output_split",
                        hierarchy_axes,
                        placement,
                    ),
                    DistributedType(
                        output, tuple(output_policies), placement
                    ),
                    tuple(inputs),
                    0,
                    "matmul-glu-output-sbp",
                ))
                split_index += 1
        return tuple(_cost_candidate(context, candidate) for candidate in values)
