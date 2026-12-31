# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense logical."""

from __future__ import annotations

from flagmega.abi.package.vectorization import (
    consumed_vector_contracts,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
)
from flagmega.compiler.core.codegen.triton.layout.single_owner import corex_g32_diagnostic
from flagmega.compiler.ops.matmul.codegen.triton.bindings.dense import corex_router_recipe
from flagmega.contracts.dense_projection import (
    _supports_local_rows,
    _supports_reduction_order,
)
from flagmega.ir import (
    DType,
    Node,
    TensorType,
    logical_type,
)
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe


def _propose_logical(
    node: Node,
    context: TritonCandidateContext,
    vector_contract,
    distribution_contract,
) -> TritonCandidateProposal | None:
    from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
        _configure_dense_implementation,
        _local_leading_rows,
        _local_scalar_last_axis_extent,
        _scalar_dtype,
        _supports_contiguous_descriptor_tiles,
    )
    from flagmega.compiler.ops.matmul.codegen.triton.select import _projection_norm_match

    input_type = logical_type(context.module.node_map[node.inputs[0]].type)
    reduction_extent = (
        input_type.shape[-1].fixed_value
        if isinstance(input_type, TensorType) and input_type.shape[-1].is_fixed
        else None
    )
    local_output_extent = _local_scalar_last_axis_extent(node.type)
    mesh = effective_execution_mesh(context.module, node)
    dynamic = mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC
    rhs_type = logical_type(context.module.node_map[node.inputs[1]].type)
    output_type = logical_type(node.type)
    cooperative_bf16 = (
        context.cooperative_grid and mesh is None and not node.attrs.get("transpose_a", False)
        and all(isinstance(value, TensorType) and value.dtype == DType.BFLOAT16
                for value in (input_type, rhs_type, output_type))
        and not node.attrs.get("round_product", False)
        and _local_leading_rows(context.module.node_map[node.inputs[0]].type) == 1
    )

    def applicable(implementation) -> bool:
        task_launch = implementation.contract.get("supports_task_launch_recipe", False)
        if (implementation.contract.get("requires_dynamic_mesh", False) and not dynamic
                or dynamic and not task_launch):
            return False
        if task_launch and (
            node.op != "math.matmul" or node.attrs.get("transpose_a", False)
            or any(not isinstance(value, TensorType) or value.rank != 2
                   or value.dtype not in (DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16)
                   or not all(dim.is_fixed for dim in value.shape)
                   for value in (input_type, rhs_type, output_type))
            or implementation.contract.get("required_weight_dtype", input_type.dtype.value) != rhs_type.dtype.value
            or output_type.dtype not in (input_type.dtype, DType.FLOAT32)
            or implementation.contract.get("required_input_dtype", input_type.dtype.value) != input_type.dtype.value
            or implementation.contract.get("required_output_dtype", output_type.dtype.value)
            != output_type.dtype.value
            or (
                implementation.contract.get("min_k") is not None
                and reduction_extent < implementation.contract["min_k"]
            )
            or (
                implementation.contract.get("max_k") is not None
                and reduction_extent > implementation.contract["max_k"]
            )
            or input_type.shape[0].fixed_value != 1
            or reduction_extent < 64
            or local_output_extent is None
            or local_output_extent < implementation.parameters["tile_n"]
            or node.metadata.get("kernel_program_kind", "ordinary") != "ordinary"
        ):
            return False
        if implementation.variant in ("mma", "mma_scalar") and (
                node.attrs.get("transpose_a")
                or (not implementation.facts.get("ordered_mma_accumulation", False)
                    and not implementation.contract.get("cooperative_bf16_gemv", False)
                    and (_local_leading_rows(context.module.node_map[node.inputs[0]].type) or 1) <= 1)
                or _scalar_dtype(input_type) not in (DType.BFLOAT16, DType.FLOAT16)
                or _scalar_dtype(input_type) != _scalar_dtype(rhs_type)):
            return False
        min_output = implementation.contract.get("minimum_local_output_extent", implementation.parameters.get("tile_n"))
        if not (
            _supports_reduction_order(implementation, node.attrs)
            and _supports_local_rows(implementation, context.module.node_map[node.inputs[0]].type)
            and (
                not implementation.contract.get("cooperative_bf16_gemv", False)
                or (
                    cooperative_bf16 and local_output_extent is not None and reduction_extent is not None
                    and local_output_extent >= min_output
                    and reduction_extent >= implementation.contract.get("min_k", implementation.parameters["block_k"])
                )
            )
        ):
            return False
        if (
            vector_contract["kind"] != "scalar"
            and int(implementation.parameters["tile_n"]) % int(vector_contract["lane_count"]) != 0
        ):
            return False
        required_transpose_b = implementation.contract.get("transpose_b")
        if (
            required_transpose_b is not None
            and bool(node.attrs.get("transpose_b", False))
            is not bool(required_transpose_b)
        ):
            return False
        maximum_local_output = implementation.contract.get(
            "maximum_local_output_extent"
        )
        if (
            maximum_local_output is not None
            and (
                local_output_extent is None
                or local_output_extent > int(maximum_local_output)
            )
        ):
            return False
        if not implementation.contract.get("requires_full_reduction_tiles", False):
            full_reduction_tiles = True
        else:
            block_k = implementation.parameters.get("block_k")
            full_reduction_tiles = (
                reduction_extent is not None
                and isinstance(block_k, int)
                and reduction_extent % block_k == 0
            )
        return full_reduction_tiles and (
            not implementation.contract.get(
                "requires_contiguous_local_tiles", False
            )
            or _supports_contiguous_descriptor_tiles(
                node,
                context.module,
                block_k=implementation.parameters.get("block_k"),
                tile_n=implementation.parameters.get("tile_n"),
                allow_partial_output=implementation.contract.get("permits_partial_output_tile", False),
            )
        )

    def logical_parameters(implementation):
        if implementation.contract.get("supports_task_launch_recipe"):
            recipe = TaskLaunchRecipe(local_output_extent, implementation.parameters["tile_n"], "ordinary")
            return {"task_mapping": recipe.to_data()}
        if (node.op == "math.vectorized_matmul" and implementation.variant == "gemv"
                and corex_g32_diagnostic(context)):
            recipe = corex_router_recipe(
                *(context.module.node_map[arg].type for arg in node.inputs),
                node.type, node.attrs, implementation.parameters,
            )
            if recipe is not None:
                return {"task_mapping": recipe.to_data()}
        return None

    variants = tuple(
        _configure_dense_implementation(
            context, implementation, vector_contract, distribution_contract,
            semantic_parameters=logical_parameters(implementation),
        )
        for implementation in context.implementations(
            "dense_matmul",
            node=node,
            input_kind="logical",
            epilogue="none",
            vectorization_kind=vector_contract["kind"],
            distribution_kind=distribution_contract["kind"],
        )
        if applicable(implementation)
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
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind="logical",
                epilogue="residual_norm_stats",
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if applicable(implementation)
        )
    assert isinstance(output_type, TensorType)
    output_dimension = output_type.shape[-1]
    output_extent = (
        output_dimension.fixed_value if output_dimension.is_fixed else None
    )
    logits_match = context.projection_logits_matches.get(node.id)
    logits_vectors = (
        None
        if logits_match is None
        else consumed_vector_contracts(
            context.module,
            {"logits_cast": (logits_match.logits, "axes")},
        )
    )
    if (
        logits_match is not None
        and logits_vectors is not None
        and output_extent is not None
    ):
        variants += tuple(
            _configure_dense_implementation(
                context,
                implementation,
                vector_contract,
                distribution_contract,
                semantic_parameters={
                    "epilogue": "cast_logits_argmax",
                    "logits_output": logits_match.logits,
                    "sampler": logits_match.sampler,
                    "consumed_vector_contracts": logits_vectors,
                },
                facts={
                    "projection_result_single_use": True,
                    "materializes_projection": False,
                    "materializes_fp32_logits": True,
                },
            )
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind="logical",
                epilogue="cast_logits_argmax",
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if applicable(implementation)
            and output_extent % int(implementation.parameters["tile_n"]) == 0
        )
    if not variants:
        return None
    default = context.choose_default("dense_matmul", variants, node=node, portable_fallback=variants[0].id)
    return TritonCandidateProposal(variants, default)
