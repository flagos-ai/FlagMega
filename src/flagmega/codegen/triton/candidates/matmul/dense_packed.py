# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense packed."""

from __future__ import annotations

from flagmega.abi.package.vectorization import (
    consumed_vector_contracts,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.contracts.dense_projection import (
    _supports_local_rows,
    _supports_reduction_order,
    supports_descriptor_weight_storage,
)
from flagmega.ir import (
    Candidate,
    DistributedType,
    Node,
    TensorType,
    logical_type,
)
from flagmega.ir.types.distributed_type import SBPBroadCast


def _propose_packed(
    node: Node,
    context: TritonCandidateContext,
    vector_contract,
    distribution_contract,
) -> TritonCandidateProposal | None:
    from flagmega.codegen.triton.candidates.matmul.dense_predicates import (
        _configure_dense_implementation,
        _last_axis_lane_count,
        _supports_lhs_staging,
        _supports_packed_descriptor_tiles,
    )
    from flagmega.codegen.triton.families.matmul import (
        _projection_norm_match,
    )

    output_type = logical_type(node.type)
    assert isinstance(output_type, TensorType)
    input_type = logical_type(context.module.node_map[node.inputs[0]].type)
    if not isinstance(input_type, TensorType):
        return None
    output_dimension = output_type.shape[-1]
    reduction_dimension = input_type.shape[-1]
    output_extent = (
        output_dimension.fixed_value * _last_axis_lane_count(output_type)
        if output_dimension.is_fixed else None
    )
    reduction_extent = (
        reduction_dimension.fixed_value if reduction_dimension.is_fixed else None
    )
    weight_type = logical_type(context.module.node_map[node.inputs[1]].type)
    packed_layout = str(node.attrs["packed_layout"])

    def applicable(epilogue: str):
        return tuple(
            implementation
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind="packed",
                epilogue=epilogue,
                packed_layout=packed_layout,
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if output_extent is not None
            and reduction_extent is not None
            and _supports_reduction_order(implementation, node.attrs)
            and (not (node.attrs.get("post_ops") and node.attrs.get("output_data_type") == "bfloat16")
                 or implementation.contract.get("supports_projection_widening_post_ops", False))
            and implementation.supports_projection_dtypes(input_type, (weight_type,), (output_type,))
            and (not implementation.contract.get("requires_unpartitioned_reduction", False)
                 or not isinstance(context.module.node_map[node.inputs[0]].type, DistributedType)
                 or isinstance(context.module.node_map[node.inputs[0]].type.axis_policies[-1], SBPBroadCast))
            and _supports_local_rows(implementation, context.module.node_map[node.inputs[0]].type)
            and (
                implementation.parameters.get("descriptor_kind") != "table"
                or isinstance(context.module.node_map[node.inputs[1]].type, DistributedType)
            )
            and supports_descriptor_weight_storage(
                implementation, context.module.node_map[node.inputs[1]].type
            )
            and _supports_lhs_staging(
                implementation, context.module.node_map[node.inputs[0]].type
            )
            and (
                implementation.contract.get("supports_masked_tiles", False)
                or (
                    (implementation.contract.get("supports_masked_output_tiles", False)
                     or output_extent % int(implementation.parameters["tile_n"]) == 0)
                    and reduction_extent % int(implementation.parameters["block_k"]) == 0
                )
            )
            and (
                not (
                    implementation.contract.get("requires_contiguous_local_tiles", False)
                    or implementation.contract.get("requires_affine_local_tiles", False)
                )
                or _supports_packed_descriptor_tiles(
                    node,
                    context.module,
                    block_k=implementation.parameters.get("block_k"),
                    tile_n=implementation.parameters.get("tile_n"),
                    affine_rhs=implementation.contract.get("requires_affine_local_tiles", False),
                    allow_output_tail=implementation.contract.get("supports_masked_output_tiles", False),
                )
            )
        )

    variants: tuple[Candidate, ...] = tuple(
        _configure_dense_implementation(
            context,
            implementation,
            vector_contract,
            distribution_contract,
            semantic_parameters={"packed_layout": packed_layout},
        )
        for implementation in applicable("none")
    )
    match = _projection_norm_match(context, node)
    if match is not None:
        fused_vectors = consumed_vector_contracts(
            context.module,
            {
                "residual_add": (match.residual_add, "axes"),
                "norm": (match.norm_consumer, "reduction_axis"),
            },
        )
    else:
        fused_vectors = None
    if match is not None and fused_vectors is not None:
        variants += tuple(
            _configure_dense_implementation(
                context,
                implementation,
                vector_contract,
                distribution_contract,
                semantic_parameters={
                    "packed_layout": packed_layout,
                    "epilogue": "residual_norm_stats",
                    "residual_add": match.residual_add,
                    "residual_input": match.residual_input,
                    "norm_consumer": match.norm_consumer,
                    "norm_stats_partials": "cta",
                    "projection_adapters": match.adapters,
                    "consumed_vector_contracts": fused_vectors,
                },
                facts={
                    "requires_reusable_function": True,
                    "projection_result_single_use": True,
                    "materializes_residual": True,
                },
            )
            for implementation in applicable("residual_norm_stats")
        )
    if not variants:
        return None
    return TritonCandidateProposal(variants, context.choose_default("dense_matmul", variants, node=node))
