# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense norm stats."""

from __future__ import annotations

from math import prod

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    consumed_vector_contracts,
    vectorization_contract,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.dialects.ftt.ops.matmul_promotion import promoted_projection_type
from flagmega.dialects.ftt.ops.packed_matmul import PackedMatMul
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _supports_local_rows,
    _supports_reduction_order,
    supports_descriptor_weight_storage,
)
from flagmega.ir import (
    DistributedType,
    DType,
    Node,
    NoneType,
    TensorType,
    TupleType,
    VectorType,
    logical_type,
)
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.tensors.k_major import k_major_layout_name


class MatMulNormStatsCandidateProvider:
    """Select a direct multi-result projection/residual/statistics kernel."""

    op_names = frozenset({"ftt.matmul_norm_stats"})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.candidates.matmul.dense_predicates import (
            _configure_dense_implementation,
            _local_norm_stats_partition_axes,
            _local_scalar_last_axis_extent,
            _output_partition_owner_count,
            _scalar_dtype,
        )

        result_type = node.type
        output_type = logical_type(result_type)
        if (
            not isinstance(output_type, TupleType)
            or len(output_type.fields) != 2
            or not isinstance(output_type.fields[0], TensorType)
            or _scalar_dtype(output_type.fields[0]) not in {DType.BFLOAT16, DType.FLOAT32}
            or bool(node.attrs["use_mean"])
        ):
            return None
        value_type = output_type.fields[0]
        axis = int(node.attrs["axis"])
        axis = axis + value_type.rank if axis < 0 else axis
        if axis != value_type.rank - 1:
            return None
        lhs = context.module.node_map[node.inputs[0]]
        rhs = context.module.node_map[node.inputs[1]]
        rhs_layout = node.attrs.get("rhs_layout")
        if rhs_layout is None:
            matmul_attrs = {
                "transpose_a": bool(node.attrs["transpose_a"]),
                "transpose_b": bool(node.attrs["transpose_b"]),
                **({"output_data_type": node.attrs["output_data_type"]} if "output_data_type" in node.attrs else {}),
                **({"reduction_order": node.attrs["reduction_order"]} if "reduction_order" in node.attrs else {}),
            }
            matmul_type = MatMul.infer_type((lhs, rhs), matmul_attrs)
            synthetic_op = MatMul.op_name
            input_kind = "logical"
            packed_layout = None
        elif rhs_layout == "k_major":
            none = Node("<none>", "builtin.none", (), NoneType())
            matmul_attrs = {
                "fused_reduce": False,
                "output_data_type": node.attrs.get("output_data_type", DType.BFLOAT16),
                "rhs_layout": "k_major",
                "reduction_order": node.attrs.get("reduction_order", "relaxed"),
            }
            matmul_type = PackedMatMul.infer_type(
                (lhs, rhs, none, none), matmul_attrs
            )
            rhs_type = logical_type(rhs.type)
            if (
                not isinstance(rhs_type, TensorType)
                or not isinstance(rhs_type.dtype, VectorType)
                or len(rhs_type.dtype.lanes) != 3
            ):
                return None
            n_vector, k_pack, k_vector = rhs_type.dtype.lanes
            packed_layout = k_major_layout_name(
                n_vector, k_pack * k_vector
            )
            synthetic_op = PackedMatMul.op_name
            input_kind = "packed"
        else:
            return None
        vector_metadata = {
            **dict(node.metadata),
            **dict(node.metadata.get("matmul_vectorization", {})),
        }
        synthetic = Node(
            node.id,
            synthetic_op,
            node.inputs[:2],
            matmul_type,
            node.effect,
            matmul_attrs,
            vector_metadata,
        )
        vector_contract = vectorization_contract(synthetic)
        distribution_contract = dense_matmul_distribution_contract(
            synthetic, context.module
        )
        residual_add = node.metadata.get("residual_add")
        residual_input = node.metadata.get("residual_input")
        norm_consumer = node.metadata.get("norm_consumer")
        # This explicit two-result op computes projection/add/statistics, not
        # NormApply. The later consumer's vector schedule is not its ABI and
        # cannot veto an otherwise legal local epilogue (or be silently fused).
        fused_vectors = consumed_vector_contracts(
            context.module,
            {
                "residual_add": (residual_add, "axes"),
                "norm": (norm_consumer, "reduction_axis"),
            },
        ) if all(isinstance(value, str) and value in context.module.node_map
                 for value in (residual_add, norm_consumer)) else None
        input_type = logical_type(lhs.type)
        reduction_extent = (
            input_type.shape[-1].fixed_value
            if isinstance(input_type, TensorType) and input_type.shape[-1].is_fixed
            else None
        )

        output_extent = _local_scalar_last_axis_extent(matmul_type)
        owner_count = _output_partition_owner_count(matmul_type)
        if (
            not isinstance(result_type, TupleType)
            or promoted_projection_type(matmul_type, result_type.fields[0]) != result_type.fields[0]
        ):
            return None
        stats_type = result_type.fields[1]
        output_partition_axes = _local_norm_stats_partition_axes(
            matmul_type, stats_type
        )
        if output_partition_axes is None:
            return None
        owner_partial_fast_path = (
            isinstance(matmul_type, DistributedType)
            and owner_count == prod(matmul_type.placement.hierarchy)
            and output_partition_axes
            == tuple(range(matmul_type.placement.rank))
        )

        applicable = _dense_statistics_predicate(
            node, lhs, context, owner_partial_fast_path, reduction_extent, output_extent, input_kind, synthetic
        )

        candidates = tuple(
            _configure_dense_implementation(
                context,
                implementation,
                vector_contract,
                distribution_contract,
                semantic_parameters={
                    "epilogue": "residual_norm_stats",
                    **(
                        {"packed_layout": packed_layout}
                        if packed_layout is not None else {}
                    ),
                    "residual_add": residual_add,
                    "residual_input": residual_input,
                    "norm_consumer": norm_consumer,
                    "projection_adapters": tuple(
                        node.metadata.get("projection_adapters", ())
                    ),
                    "consumed_vector_contracts": fused_vectors or {},
                    "explicit_results": ("value", "norm_stats"),
                    "owner_count": owner_count,
                    "statistics_kind": str(
                        implementation.contract["statistics_kind"]
                    ),
                    "output_partition_axes": output_partition_axes,
                },
                facts={
                    "projection_result_single_use": True,
                    "materializes_residual": True,
                    "explicit_norm_stats_result": True,
                },
            )
            for implementation in context.implementations(
                "dense_matmul",
                node=node,
                input_kind=input_kind,
                epilogue="residual_norm_stats",
                vectorization_kind=vector_contract["kind"],
                distribution_kind=distribution_contract["kind"],
            )
            if applicable(implementation)
        )
        if not candidates:
            return None
        return TritonCandidateProposal(
            candidates,
            context.choose_default("dense_matmul", candidates, node=node),
        )


def _dense_statistics_predicate(
    node, lhs, context, owner_partial_fast_path, reduction_extent, output_extent, input_kind, synthetic
):
    from flagmega.codegen.triton.candidates.matmul.dense_predicates import (
        _supports_contiguous_descriptor_tiles,
        _supports_lhs_staging,
        _supports_packed_descriptor_tiles,
    )

    def applicable(implementation) -> bool:
        if (not _supports_reduction_order(implementation, node.attrs)
                or not _supports_local_rows(implementation, lhs.type)):
            return False
        if not _supports_lhs_staging(implementation, lhs.type):
            return False
        if implementation.parameters.get("lhs_copy_kind") == "prefer_async":
            backing = lhs
            while backing.op == "distributed.sharded_view":
                backing = context.module.node_map[backing.inputs[0]]
            if backing.op == "builtin.var":
                return False
        # This op fuses a projection, so it reaches the same
        # `host_tensor_descriptor` implementations the plain dense_matmul
        # provider does and owes the weight the same storage rule: a single
        # canonical map would oblige every chip to hold the whole weight.
        if not supports_descriptor_weight_storage(
            implementation, context.module.node_map[node.inputs[1]].type
        ):
            return False
        statistics_kind = implementation.contract.get("statistics_kind")
        if statistics_kind == "owner_partial":
            if not owner_partial_fast_path:
                return False
        elif statistics_kind != "local_shard":
            return False
        block_k = implementation.parameters.get("block_k")
        tile_n = implementation.parameters.get("tile_n")
        full_tiles = (
            reduction_extent is not None
            and isinstance(block_k, int)
            and reduction_extent % block_k == 0
            and output_extent is not None
            and isinstance(tile_n, int)
            and output_extent % tile_n == 0
        )
        if not implementation.contract.get(
            "requires_full_reduction_tiles", False
        ):
            full_tiles = True
        if not full_tiles:
            return False
        min_reduction_tiles = implementation.contract.get("min_reduction_tiles")
        if min_reduction_tiles is not None and (
            reduction_extent is None or reduction_extent < block_k * min_reduction_tiles
        ):
            return False
        affine_rhs = implementation.contract.get("requires_affine_local_tiles", False)
        if not (implementation.contract.get("requires_contiguous_local_tiles", False) or affine_rhs):
            return True
        descriptor_proof = (
            _supports_packed_descriptor_tiles
            if input_kind == "packed"
            else _supports_contiguous_descriptor_tiles
        )
        return descriptor_proof(
            synthetic,
            context.module,
            block_k=block_k,
            tile_n=tile_n,
            **({"affine_rhs": affine_rhs} if input_kind == "packed" else {}),
        )

    return applicable
