# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense packed."""

from __future__ import annotations

from flagmega.abi.package.vectorization import (
    consumed_vector_contracts,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.renderers.matmul.dense import corex_packed_projection_tiles
from flagmega.contracts import legacy_decode
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _supports_local_rows,
    _supports_reduction_order,
    supports_descriptor_weight_storage,
)
from flagmega.ir import (
    Candidate,
    DistributedType,
    Node,
    NoneType,
    TensorType,
    VectorType,
    logical_type,
)
from flagmega.ir.ops.tensors.k_major import k_major_layout_name
from flagmega.ir.types.distributed_type import SBPBroadCast


def _propose_packed(
    node: Node,
    context: TritonCandidateContext,
    vector_contract,
    distribution_contract,
) -> TritonCandidateProposal | None:
    from flagmega.codegen.triton.candidates.matmul.dense_matmul import (
        _corex_hc_down_decode_default,
        _projection_norm_match,
    )
    from flagmega.codegen.triton.candidates.matmul.dense_predicates import (
        _closed_projection_norm,
        _configure_dense_implementation,
        _last_axis_lane_count,
        _supports_lhs_staging,
        _supports_packed_argmax,
        _supports_packed_descriptor_tiles,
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
    if node.op == 'ftt.packed_matmul':
        if (
            not isinstance(weight_type, TensorType)
            or not isinstance(weight_type.dtype, VectorType)
            or len(weight_type.dtype.lanes) != 3
        ):
            return None
        n_vector, k_pack, k_vector = weight_type.dtype.lanes
        packed_layout = k_major_layout_name(
            n_vector, k_pack * k_vector
        )
    else:
        packed_layout = str(node.attrs["packed_layout"])

    def packed_parameters(implementation):
        parameters = {"packed_layout": packed_layout}
        if (
            node.op == "ftt.packed_matmul"
            and implementation.variant == "packed_k_major_gemv"
            and packed_layout == "k_major_n8_k16"
            and context.module.metadata.get("model_type") == legacy_decode.MODEL_TYPE
            and getattr(context.target, "single_cta_diagnostic", False)
            and not (node.attrs.get("fused_reduce") or node.attrs.get("post_ops"))
            and all(isinstance(context.module.node_map[arg].type, NoneType) for arg in node.inputs[2:])
        ):
            tiles = corex_packed_projection_tiles(
                *(context.module.node_map[arg].type for arg in node.inputs[:2]),
                node.type, implementation.parameters["tile_n"],
            )
            if tiles is not None:
                parameters["task_mapping"] = tiles[0].to_data()
        return parameters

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
            semantic_parameters=packed_parameters(implementation),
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
    logits_match = context.projection_logits_matches.get(node.id)
    fused = ()
    if logits_match is not None and _supports_packed_argmax(node, context, logits_match):
        norm, norm_views = _closed_projection_norm(node, context.module)
        fused = tuple(
            _configure_dense_implementation(
                context, implementation, vector_contract, distribution_contract,
                semantic_parameters={
                    "packed_layout": packed_layout,
                    "epilogue": "cast_logits_argmax",
                    "logits_output": logits_match.logits,
                    "sampler": logits_match.sampler,
                    "logits_cast": logits_match.cast,
                    "projection_adapters": logits_match.adapters,
                    "lhs_norm": norm,
                    "lhs_norm_views": norm_views,
                },
                facts={"materializes_fp32_logits": True},
            )
            for implementation in applicable("cast_logits_argmax")
            if reduction_extent == implementation.parameters["lhs_stage_extent"]
        )
        variants += fused
    if not variants:
        return None
    has_fused = bool(fused) or (match is not None and fused_vectors is not None)
    default = _corex_hc_down_decode_default(
        node,
        context,
        variants,
        has_fused=has_fused,
        input_type=input_type,
        weight_type=weight_type,
        output_type=output_type,
        packed_layout=packed_layout,
        reduction_extent=reduction_extent,
        output_extent=output_extent,
    )
    return TritonCandidateProposal(
        variants,
        default
        if default is not None
        else context.choose_default("dense_matmul", fused or variants, node=None if fused else node),
    )
