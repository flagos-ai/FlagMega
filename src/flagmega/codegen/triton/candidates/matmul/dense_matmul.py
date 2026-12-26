# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense matmul."""

from __future__ import annotations

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    vectorization_contract,
)
from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_g32_diagnostic
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import _supports_local_rows as _supports_local_rows
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    _supports_reduction_order as _supports_reduction_order,
)
from flagmega.dialects.hardware.nvidia.sm90.ops.dense_projection import (
    supports_descriptor_weight_storage,
)
from flagmega.errors import CodegenError
from flagmega.ir import (
    Candidate,
    DType,
    Node,
    NoneType,
    TensorType,
    VectorType,
    logical_type,
)
from flagmega.ir.formats.split_product import split_wmma_shape
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, ExecutionMeshKind, effective_execution_mesh
from flagmega.ir.schemas.launch_recipe import TaskLaunchRecipe

# Guarded BI-V150 x=1/b decode HC_down (M=1, K=8192, N=264) tile_n=8 toggle.
_COREX_HC_DOWN_DECODE_TN8 = True


def _projection_norm_match(context, node):
    if (
        getattr(context.target, "name", None) == "cpu-aarch64"
        or not context.is_reusable(node)
    ):
        return None
    return context.projection_norm_matches.get(node.id)


class DenseMatmulCandidateProvider:
    op_names = frozenset({
        "math.matmul", "math.packed_dense_matmul", "math.vectorized_matmul",
        'ftt.packed_matmul'})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.candidates.matmul.dense_predicates import (
            _configure_dense_implementation,
            _scalar_dtype,
        )

        tiles = [item for item in context.implementations("dense_matmul") if item.variant == "split_wmma"]
        if tiles and (shape := split_wmma_shape(node, context.module)) is not None:
            mesh = effective_execution_mesh(context.module, node)
            if mesh is not None and mesh.kind is ExecutionMeshKind.DYNAMIC:
                tasks = -(-shape[0] // tiles[0].parameters["tile_m"]) * (shape[1] // tiles[0].parameters["tile_n"])
                candidate = _configure_dense_implementation(
                    context, tiles[0], vectorization_contract(node),
                    dense_matmul_distribution_contract(node, context.module),
                    semantic_parameters={"task_mapping": TaskLaunchRecipe(tasks, 1, "ordinary").to_data()})
                return TritonCandidateProposal((candidate,), candidate.id)
        if node.attrs.get("round_product"):
            mesh = effective_execution_mesh(context.module, node)
            is_amd = getattr(context.target, "codegen_architecture", None) == "gfx1151"
            if mesh is not None and mesh.fixed_size == 1:
                out_t = logical_type(node.type)
                in_t = logical_type(context.module.node_map[node.inputs[0]].type)
                out_n = out_t.shape[-1].fixed_value if isinstance(out_t, TensorType) and out_t.shape[-1].is_fixed else 0
                in_k = in_t.shape[-1].fixed_value if isinstance(in_t, TensorType) and in_t.shape[-1].is_fixed else 0
                options = tuple(_configure_dense_implementation(
                                    context, implementation, vectorization_contract(node),
                                    dense_matmul_distribution_contract(node, context.module))
                                for implementation in context.implementations("dense_matmul", node=node)
                                if implementation.variant == "warp_gemv"
                                and (not is_amd or out_n % implementation.parameters["tile_n"] == 0))
                if not options:
                    return None
                preferred = options[0].id
                if is_amd:
                    want_tile = 64 if (out_n >= 4096 and in_k <= 512 and out_n % 64 == 0) else 4
                    for opt in options:
                        if opt.parameters.get("tile_n") == want_tile:
                            preferred = opt.id
                            break
                default = context.choose_default("dense_matmul", options, node=node, portable_fallback=preferred)
                if is_amd:
                    default = preferred
                return TritonCandidateProposal(options, default)
            if not is_amd:
                return None
            out_t = logical_type(node.type)
            if not (isinstance(out_t, TensorType) and _scalar_dtype(out_t) == DType.FLOAT32):
                return None
        output_type = logical_type(node.type)
        if (
            not isinstance(output_type, TensorType)
            or _scalar_dtype(output_type) not in {DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32}
        ):
            return None
        vector_contract = vectorization_contract(node)
        distribution_contract = dense_matmul_distribution_contract(
            node, context.module
        )
        if node.op == "math.vectorized_matmul":
            # Survivors of the offline N-major weight pack lower through the
            # reviewed logical GEMV path; their attrs own the output lanes.
            return self._propose_logical(
                node, context, vector_contract, distribution_contract
            )
        if node.op in {"math.packed_dense_matmul", 'ftt.packed_matmul'}:
            return self._propose_packed(
                node, context, vector_contract, distribution_contract
            )
        return self._propose_logical(
            node, context, vector_contract, distribution_contract
        )

    def _propose_packed(self, *args, **kwargs):
        from flagmega.codegen.triton.candidates.matmul.dense_packed import _propose_packed

        return _propose_packed(*args, **kwargs)

    def _propose_logical(self, *args, **kwargs):
        from flagmega.codegen.triton.candidates.matmul.dense_logical import _propose_logical

        return _propose_logical(*args, **kwargs)


def _corex_hc_down_decode_default(
    node: Node,
    context: TritonCandidateContext,
    variants: tuple[Candidate, ...],
    *,
    has_fused: bool,
    input_type: TensorType,
    weight_type: object,
    output_type: TensorType,
    packed_layout: str,
    reduction_extent: int | None,
    output_extent: int | None,
) -> str | None:
    if type(_COREX_HC_DOWN_DECODE_TN8) is not bool:
        raise CodegenError("CoreX decode HC_down TN8 control must be a bool.")
    if not _COREX_HC_DOWN_DECODE_TN8 or has_fused:
        return None
    if not corex_g32_diagnostic(context):
        return None
    if (
        node.op != "ftt.packed_matmul"
        or packed_layout != "k_major_n8_k16"
        or node.attrs.get("fused_reduce")
        or node.attrs.get("post_ops")
        or node.attrs.get("pre_ops")
        or any(not isinstance(context.module.node_map[arg].type, NoneType) for arg in node.inputs[2:])
    ):
        return None
    if (
        node.metadata.get("kernel_program_kind") not in (None, "ordinary")
        or context.module.metadata.get("kernel_program_kind") not in (None, "ordinary")
    ):
        return None
    mesh = effective_execution_mesh(context.module, node)
    if mesh is not None and mesh not in (ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic()):
        return None
    if (
        not isinstance(weight_type, TensorType)
        or input_type.rank != 2
        or output_type.rank != 2
        or not input_type.shape[0].is_fixed
        or input_type.shape[0].fixed_value != 1
        or not output_type.shape[0].is_fixed
        or output_type.shape[0].fixed_value != 1
        or (reduction_extent, output_extent) != (8192, 264)
        or input_type.dtype != DType.BFLOAT16
        or weight_type.dtype != VectorType(DType.BFLOAT16, (8, 2, 8))
        or tuple(axis.value for axis in weight_type.shape) != (512, 33)
        or output_type.dtype != VectorType(DType.BFLOAT16, (8,))
        or tuple(axis.value for axis in output_type.shape) != (1, 33)
    ):
        return None
    operands = (
        context.module.node_map[node.inputs[0]].type,
        context.module.node_map[node.inputs[1]].type,
        node.type,
    )
    if not all(corex_complete_view(value) for value in operands):
        return None
    if not any("task_mapping" in candidate.parameters for candidate in variants):
        return None
    expected_mapping = TaskLaunchRecipe(33, 1, "ordinary").to_data()
    candidate_id = "tir.dense_matmul.packed_k_major_gemv_tn8_bk256"
    for candidate in variants:
        if candidate.id != candidate_id:
            continue
        parameters = candidate.parameters
        if (
            parameters.get("variant") == "packed_k_major_gemv"
            and parameters.get("tile_n") == 8
            and parameters.get("block_k") == 256
            and parameters.get("epilogue", "none") == "none"
            and parameters.get("task_mapping") == expected_mapping
            and "compute_num_warps" not in parameters
            and "exact_num_warps" not in parameters
        ):
            return candidate.id
        raise CodegenError(
            "CoreX decode HC_down TN8 candidate ABI does not match the expected 33-CTA ordinary recipe."
        )
    return None


from flagmega.codegen.triton.candidates.matmul.dense_norm_stats import (
    MatMulNormStatsCandidateProvider as MatMulNormStatsCandidateProvider,
)

__all__ = [
    "DenseMatmulCandidateProvider",
    "MatMulNormStatsCandidateProvider",
    "supports_descriptor_weight_storage",
]
