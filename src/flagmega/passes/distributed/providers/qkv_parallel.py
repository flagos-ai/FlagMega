# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qkv parallel."""

from __future__ import annotations

from dataclasses import replace
from itertools import product as cartesian_product

from flagmega.ir import (
    SBP,
    DistributedType,
    NoneType,
    SBPPartial,
    SBPSplit,
    TupleType,
    VectorType,
    is_distributable,
    scale_split_units,
)
from flagmega.ir.types.distributed_inference import broadcast_type, tensor_of
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _matmul_work as _matmul_work
from flagmega.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.qkv_layouts import (
    _PACKED_QKV_OBJECTIVE,
    _have_coupled_qkv_output_policies,
    _packed_qkv_local_shape_cost,
    _qkv_tail_types,
    _target_qkv_cost,
)
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


class PackedQKVParallelLinearCandidateProvider(DistributedCandidateProviderBase):
    """Couple Q/K/V K/N policies like nncase's packed-QKV provider."""

    op_names = frozenset({"ftt.packed_qkv_parallel_linear"})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        module = context.module
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 3:
            return ()
        output_fields = tuple(tensor_of(field) for field in node.type.fields)
        if any(not isinstance(field.dtype, VectorType) for field in output_fields):
            return ()
        n_vectors = tuple(field.dtype.lanes[0] for field in output_fields)
        if len(set(n_vectors)) != 1:
            return ()
        n_vector = n_vectors[0]
        input_tensor = tensor_of(module.node_map[node.inputs[0]].type)
        weights = tuple(
            tensor_of(module.node_map[input_id].type)
            for input_id in node.inputs[1:4]
        )
        if any(
            not isinstance(weight.dtype, VectorType)
            or weight.dtype.lanes[0] != n_vector
            for weight in weights
        ):
            return ()
        k_lane_products = tuple(
            weight.dtype.lanes[1] * weight.dtype.lanes[2]
            for weight in weights
            if isinstance(weight.dtype, VectorType)
        )
        if len(k_lane_products) != 3:
            return ()
        tails = tuple(module.node_map[input_id].type for input_id in node.inputs[4:13])
        work = min(
            sum(_matmul_work(output, input_tensor) for output in output_fields),
            2_000_000_000,
        )
        placement = context.placement
        replicated = _replicated(context, work)
        candidates = [replace(
            replicated,
            operation_cost=_packed_qkv_local_shape_cost(
                replicated.input_types[0],
                replicated.return_type,
                work,
            ),
            **_PACKED_QKV_OBJECTIVE,
        )]

        output_splits: list[
            tuple[tuple[int, ...], tuple[SBPSplit, SBPSplit, SBPSplit]]
        ] = []
        for output_axes in _mesh_axis_combinations(placement):
            per_output_policies = tuple(
                context.split_candidates(
                    output, 1, output_axes, purpose="output"
                )
                for output in output_fields
            )
            for output_policies in cartesian_product(*per_output_policies):
                if (
                    not _have_coupled_qkv_output_policies(output_policies)
                    or not all(
                        is_distributable(
                            output,
                            (SBP.broadcast(), output_policy),
                            placement,
                        )
                        and is_distributable(
                            weight,
                            (SBP.broadcast(), output_policy),
                            placement,
                        )
                        for output, weight, output_policy in zip(
                            output_fields, weights, output_policies, strict=True
                        )
                    )
                ):
                    continue
                output_splits.append((output_axes, output_policies))

        for output_index, (output_axes, output_policies) in enumerate(output_splits):
            output_types = TupleType(tuple(
                DistributedType(
                    output,
                    (SBP.broadcast(), output_policy),
                    placement,
                )
                for output, output_policy in zip(output_fields, output_policies, strict=True)
            ))
            inputs = (
                broadcast_type(input_tensor, placement),
                *(
                    DistributedType(
                        weight,
                        (SBP.broadcast(), output_policy),
                        placement,
                    )
                    for weight, output_policy in zip(weights, output_policies, strict=True)
                ),
                *_qkv_tail_types(
                    tails,
                    placement,
                    output_policies=output_policies,
                    partial=False,
                ),
            )
            local_work = max(work // _shard_count(placement, output_axes), 1)
            candidates.append(DistributedCandidate(
                _candidate_id(
                    node.id,
                    f"variant_{output_index}.output_split",
                    output_axes,
                    placement,
                ),
                output_types,
                tuple(inputs),
                _packed_qkv_local_shape_cost(inputs[0], output_types, local_work),
                "packed-qkv-output-sbp",
                **_PACKED_QKV_OBJECTIVE,
            ))

        if (node.attrs.get("reduction_order", "relaxed") == "relaxed"
                and all(isinstance(value, NoneType) for value in tails[:3])):
            reduction_splits: list[
                tuple[tuple[int, ...], SBPSplit, tuple[SBPSplit, ...]]
            ] = []
            for reduction_axes in _mesh_axis_combinations(placement):
                for input_k_policy in context.split_candidates(
                    input_tensor, 1, reduction_axes, purpose="reduction"
                ):
                    weight_k_policies = tuple(
                        scale_split_units(input_k_policy, 1, lane_product)
                        for lane_product in k_lane_products
                    )
                    if any(policy is None for policy in weight_k_policies):
                        continue
                    typed_weight_k_policies = tuple(
                        policy
                        for policy in weight_k_policies
                        if isinstance(policy, SBPSplit)
                    )
                    if len(typed_weight_k_policies) != 3 or not all(
                        is_distributable(
                            weight,
                            (weight_k_policy, SBP.broadcast()),
                            placement,
                        )
                        for weight, weight_k_policy in zip(
                            weights, typed_weight_k_policies, strict=True
                        )
                    ):
                        continue
                    reduction_splits.append(
                        (reduction_axes, input_k_policy, typed_weight_k_policies)
                    )

            for reduction_index, (
                reduction_axes,
                input_k_policy,
                weight_k_policies,
            ) in enumerate(reduction_splits):
                output_types = TupleType(tuple(
                    DistributedType(
                        output,
                        (SBP.broadcast(), SBP.broadcast()),
                        placement,
                        partial=SBPPartial(reduction_axes),
                    )
                    for output in output_fields
                ))
                inputs = (
                    DistributedType(
                        input_tensor,
                        (SBP.broadcast(), input_k_policy),
                        placement,
                    ),
                    *(
                        DistributedType(
                            weight,
                            (weight_k_policy, SBP.broadcast()),
                            placement,
                        )
                        for weight, weight_k_policy in zip(
                            weights, weight_k_policies, strict=True
                        )
                    ),
                    *_qkv_tail_types(
                        tails,
                        placement,
                        output_policies=(
                            SBP.broadcast(),
                            SBP.broadcast(),
                            SBP.broadcast(),
                        ),
                        partial=True,
                    ),
                )
                local_work = max(
                    work // _shard_count(placement, reduction_axes), 1
                )
                candidates.append(DistributedCandidate(
                    _candidate_id(
                        node.id,
                        f"variant_{reduction_index}.reduction_split",
                        reduction_axes,
                        placement,
                    ),
                    output_types,
                    tuple(inputs),
                    _packed_qkv_local_shape_cost(
                        inputs[0], output_types, local_work
                    ),
                    "packed-qkv-K-sbp-partial",
                    **_PACKED_QKV_OBJECTIVE,
                ))

                for output_index, (output_axes, output_policies) in enumerate(
                    output_splits
                ):
                    if set(reduction_axes).intersection(output_axes):
                        continue
                    hybrid_outputs = TupleType(tuple(
                        DistributedType(
                            output,
                            (SBP.broadcast(), output_policy),
                            placement,
                            partial=SBPPartial(reduction_axes),
                        )
                        for output, output_policy in zip(
                            output_fields, output_policies, strict=True
                        )
                    ))
                    hybrid_inputs = (
                        DistributedType(
                            input_tensor,
                            (SBP.broadcast(), input_k_policy),
                            placement,
                        ),
                        *(
                            DistributedType(
                                weight,
                                (weight_k_policy, output_policy),
                                placement,
                            )
                            for weight, weight_k_policy, output_policy in zip(
                                weights, weight_k_policies, output_policies, strict=True
                            )
                        ),
                        *_qkv_tail_types(
                            tails,
                            placement,
                            output_policies=output_policies,
                            partial=True,
                        ),
                    )
                    local_work = max(
                        work // (
                            _shard_count(placement, reduction_axes)
                            * _shard_count(placement, output_axes)
                        ),
                        1,
                    )
                    candidates.append(DistributedCandidate(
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
                        hybrid_outputs,
                        tuple(hybrid_inputs),
                        _packed_qkv_local_shape_cost(
                            hybrid_inputs[0], hybrid_outputs, local_work
                        ),
                        "packed-qkv-output-K-sbp-partial",
                        **_PACKED_QKV_OBJECTIVE,
                    ))
        return tuple(_target_qkv_cost(context, candidate) for candidate in candidates)
