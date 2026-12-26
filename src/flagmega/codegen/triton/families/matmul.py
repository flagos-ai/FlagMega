# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense projection matching, scheduling, and source recipes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    vectorization_contract,
)
from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.codegen.triton.layout.single_owner import corex_complete_view, corex_g32_diagnostic
from flagmega.codegen.triton.scheduler import ScheduleConfig, packed_gemv_register_tile
from flagmega.codegen.triton.synthesizer import TemplateRecipe
from flagmega.contracts.dense_projection import _supports_local_rows as _supports_local_rows
from flagmega.contracts.dense_projection import (
    _supports_reduction_order as _supports_reduction_order,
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

if TYPE_CHECKING:
    from flagmega.codegen.triton.candidates.core import TritonCandidateContext, TritonCandidateProposal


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
        from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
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
        compact = _propose_contiguous_matmul(node, context, vector_contract, distribution_contract)
        if compact is not None:
            return compact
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


def _propose_contiguous_matmul(node, context, vector_contract, distribution_contract):
    from flagmega.codegen.triton.candidates.core import TritonCandidateProposal
    from flagmega.codegen.triton.candidates.matmul.dense_predicates import _configure_dense_implementation
    from flagmega.codegen.triton.families.platforms.nvidia.sm120.projection import contiguous_dense_parameters

    if context.codegen_backend not in (None, "triton"):
        return None
    implementations = tuple(
        item for item in context.implementations("dense_matmul", node=node)
        if item.variant == "sm120_contiguous"
    )
    if implementations and (parameters := contiguous_dense_parameters(node, context.module)) is not None:
        candidate = _configure_dense_implementation(
            context, implementations[0], vector_contract, distribution_contract, semantic_parameters=parameters,
        )
        return TritonCandidateProposal((candidate,), candidate.id)
    return None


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


def packed_mma_accumulator_implementations():
    """Expose the FP32 accumulator without an intermediate BF16 store.

    ``accumulation_splits`` partitions complete K tiles, then merges the FP32
    partials in ascending order. A profile may request this algorithm explicitly;
    it is not a cross-CTA or cross-chip reduction.
    """
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_accumulator",
            "dense_matmul",
            "packed_k_major_mma_accumulator",
            {"block_k": 128, "tile_n": 16, "compute_num_warps": 8, "accumulation_splits": 1,
             "weight_load_layout": "coalesced"},
            {
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "required_input_dtype": "bfloat16",
                "requires_unpartitioned_reduction": True,
                "supports_masked_tiles": True,
            },
            requires=("mma_v3",),
            facts={"portable_triton": False, "ordered_mma_accumulation": True},
        ),
    )


def packed_mma_prefetch_implementations():
    """Keep K32 MMA accumulation while batching global operand fetches."""
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_prefetch",
            "dense_matmul",
            "packed_k_major_mma_prefetch",
            {"block_k": 32, "tile_n": 16, "compute_num_warps": 8, "prefetch_elements": 16384, "prefetch_max_k": 2048},
            {
                "supports_local_row_loop": True,
                "input_kind": "packed",
                "epilogue": "none",
                "vectorization_kind": "output_axis",
                "distribution_kind": "canonical",
                "packed_layout": "k_major_n8_k16",
                "required_input_dtype": "bfloat16",
                "required_output_dtype": "bfloat16",
                "required_weight_dtype": "bfloat16",
                "requires_unpartitioned_reduction": True,
                "supports_masked_tiles": True,
            },
            requires=("mma_v3",),
            facts={"portable_triton": False, "ordered_mma_accumulation": True},
        ),
    )


def packed_mma_norm_stats_implementations():
    """Preserve ordered projection stores inside a multirow RMS epilogue."""
    return (
        TritonImplementation(
            "tir.dense_matmul.packed_k_major_mma_norm_stats", "dense_matmul", "packed_k_major_mma_norm_stats",
            {"block_k": 128, "tile_n": 16, "compute_num_warps": 8,
             "accumulation_splits": 1, "weight_load_layout": "coalesced"},
            {"supports_local_row_loop": True, "input_kind": "packed", "epilogue": "residual_norm_stats",
             "vectorization_kind": "output_axis", "distribution_kind": "canonical",
             "packed_layout": "k_major_n8_k16", "required_input_dtype": "bfloat16",
             "requires_unpartitioned_reduction": True, "supports_masked_tiles": True,
             "statistics_kind": "local_shard"},
            requires=("mma_v3",),
            facts={"ordered_mma_accumulation": True, "owner_local_stats": True, "internal_grid_barriers": 0},
        ),
    )


def ordered_mma_glu_implementations():
    """Fuse two ordered projections while retaining their BF16 stores."""
    return tuple(TritonImplementation(
        "tir.dense_matmul_glu.ordered_mma_" + kind, "dense_matmul_glu", "ordered_mma",
        {"block_k": 128, "tile_n": 16, "compute_num_warps": 8, "accumulation_splits": 1},
        {"input_kind": kind, "fusion": "none", **({"packed_layout": "k_major_n8_k16"} if kind == "packed" else {})},
        requires=("mma_v3",), facts={"ordered_mma_accumulation": True},
    ) for kind in ("logical", "packed"))


def packed_projection_argmax_implementations():
    """SM90 descriptor pipelines with a full staged activation row."""
    from flagmega.contracts.shared_workspace import NVMMA_SHARED_ALIGNMENT_BYTES
    from flagmega.ir import (
        TIRSharedWorkspaceDescriptor,
        TIRTransferPipelineChannel,
        TIRTransferPipelineContract,
        tensor_type,
    )

    return tuple(
        TritonImplementation(
            f"tir.dense_matmul.packed_projection_argmax_tn{tile_n}_bk{block_k}_c{capacity}",
            "dense_matmul", "packed_tensor_descriptor_smem_pipeline_gemv",
            {
                "block_k": block_k, "tile_n": tile_n, "num_stages": capacity,
                "reduction_group": 128, "consumer_warps": 8, "worker_width": 32,
                "producer_warps": 1, "producer_registers": 24, "descriptor_kind": "table",
                "lhs_stage_extent": 2048, "lhs_copy_tile": 2048,
            },
            {
                "input_kind": "packed", "epilogue": "cast_logits_argmax", "vectorization_kind": "output_axis",
                "distribution_kind": "canonical", "packed_layout": "k_major_n8_k16",
                "requires_full_reduction_tiles": True, "requires_affine_local_tiles": True,
                "requires_unpartitioned_reduction": True, "supports_masked_output_tiles": True,
                "required_input_dtype": "bfloat16", "required_weight_dtype": "bfloat16",
            },
            requires=("tma", "warp_specialize", "cooperative_grid", "grid_sync"),
            facts={"host_tensor_descriptor": True, "host_tensor_descriptor_table": True,
                   "transfer_pipeline": True, "internal_grid_barriers": 1, "required_codegen_backend": "triton"},
            shared_workspaces=(
                TIRSharedWorkspaceDescriptor(
                    "weight_stage", tensor_type("bfloat16", (capacity, block_k // 16, tile_n // 8, 2, 64)),
                    NVMMA_SHARED_ALIGNMENT_BYTES, matrix_compatible=True,
                ),
                TIRSharedWorkspaceDescriptor("lhs_stage", tensor_type("bfloat16", (1, 2048)),
                                             NVMMA_SHARED_ALIGNMENT_BYTES, matrix_compatible=True),
            ),
            transfer_pipeline=TIRTransferPipelineContract(
                (TIRTransferPipelineChannel("weight", source_argument_indices=(1,), shared_workspace_indices=(0,),
                                            source_alignment_bytes=16),),
                capacity=capacity, consumer_shared_workspace_indices=(1,),
            ),
        )
        for tile_n, block_k, capacity in ((16, 1024, 4), (64, 512, 3), (32, 512, 4))
    )


_DENSE = "kernels/matmul/dense_matmul"
_GLU = "kernels/matmul/dense_matmul_glu"
_GEMV = "families/templates/gemv.py.jinja"


def packed_qkv_register_candidate(base: TritonImplementation, registers_per_unit: int) -> TritonImplementation:
    """Keep the packed K reduction layout while narrowing the output tile."""
    parameters = base.parameters
    schedule = ScheduleConfig("warp_gemv", 1, int(parameters["tile_n"]), int(parameters["block_k"]),
                              num_warps=int(parameters["compute_num_warps"]))
    tile = packed_gemv_register_tile(schedule, registers_per_unit)
    return replace(
        base, id="tir.qkv_parallel_linear.packed_layout_gemv_bounded",
        parameters={**parameters, "tile_n": tile},
    )


def template_recipes() -> dict[str, TemplateRecipe]:
    recipes = {
        f"{directory}/_local_accumulate.py.jinja": TemplateRecipe(
            _GEMV, {"gemv_helper_only": True, "paired_weights": paired},
        )
        for directory, paired in ((_DENSE, False), (_GLU, True))
    }
    for variant in ("gemv", "packed_k_major_gemv", "split_k_gemv",
                    "split_k_n_packed_k_major_gemv", "split_k_packed_k_major_gemv"):
        neutral_label = variant in {"split_k_gemv", "split_k_packed_k_major_gemv"}
        label = "(platform-neutral)" if neutral_label else "platform=generic"
        recipes[f"{_DENSE}/{variant}.py.jinja"] = TemplateRecipe(
            _GEMV, {"gemv_variant": variant, "gemv_label": label, "paired_weights": False},
        )
    for variant in ("gemv", "packed_k_major_gemv"):
        recipes[f"{_GLU}/{variant}.py.jinja"] = TemplateRecipe(
            _GEMV, {"gemv_variant": variant, "gemv_label": "platform=generic", "paired_weights": True},
        )
    recipes[f"{_DENSE}/platforms/amd/split_k_n_packed_k_major_gemv.py.jinja"] = TemplateRecipe(
        _GEMV, {
            "gemv_variant": "split_k_n_packed_k_major_gemv", "gemv_label": "platform=amd", "paired_weights": False,
            # The renderer proves the contiguous run before asserting it in
            # the kernel and plans prefetch only on supported hardware.
            "dense_matmul_weight_k_hint": True, "dense_matmul_weight_prefetch": True,
        },
    )
    amd_qkv = "kernels/matmul/qkv_parallel_linear/platforms/amd"
    for prefix, rotate in (("", False), ("gfx1201/", True)):
        architecture = " architecture=gfx1201" if rotate else ""
        recipes[f"{amd_qkv}/{prefix}packed_fused_gemv.py.jinja"] = TemplateRecipe(
            "families/templates/packed_qkv_gemv.py.jinja", {"qkv_rotate_owner_n_tiles": rotate},
            header=f"qkv_parallel_linear/packed_fused_gemv platform=amd{architecture}",
        )
    return recipes
