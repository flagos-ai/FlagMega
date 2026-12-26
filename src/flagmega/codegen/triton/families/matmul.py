# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense projection matching, scheduling, and source recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    vectorization_contract,
)
from flagmega.codegen.triton.synthesizer import TemplateRecipe
from flagmega.contracts.dense_projection import _supports_local_rows as _supports_local_rows
from flagmega.contracts.dense_projection import (
    _supports_reduction_order as _supports_reduction_order,
)
from flagmega.ir import (
    DType,
    Node,
    QuantizedTensorType,
    TensorType,
    logical_type,
)
from flagmega.ir.formats.split_product import split_wmma_shape
from flagmega.ir.schemas.execution_mesh import ExecutionMeshKind, effective_execution_mesh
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
    op_names = frozenset({'math.matmul'})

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

        if isinstance(context.module.node_map[node.inputs[1]].type, QuantizedTensorType):
            from flagmega.codegen.triton.families.quantized_matmul import propose_quantized_matmul

            return propose_quantized_matmul(node, context)

        if node.op == "math.matmul":
            from flagmega.codegen.triton.families.symbolic_matmul import propose_symbolic_matmul

            if (proposal := propose_symbolic_matmul(node, context)) is not None:
                return proposal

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
        return self._propose_logical(
            node, context, vector_contract, distribution_contract
        )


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
    if implementations:
        hardware = getattr(context.target, "hardware", None)
        parameters = contiguous_dense_parameters(node, context.module, hardware=hardware)
    else:
        parameters = None
    if parameters is not None:
        candidate = _configure_dense_implementation(
            context, implementations[0], vector_contract, distribution_contract, semantic_parameters=parameters,
        )
        return TritonCandidateProposal((candidate,), candidate.id)
    return None


_DENSE = "kernels/matmul/dense_matmul"
_GEMV = "families/templates/gemv.py.jinja"


def template_recipes() -> dict[str, TemplateRecipe]:
    recipes = {f"{_DENSE}/_local_accumulate.py.jinja": TemplateRecipe(_GEMV, {"gemv_helper_only": True})}
    for variant in ("gemv", "packed_k_major_gemv", "split_k_gemv",
                    "split_k_n_packed_k_major_gemv", "split_k_packed_k_major_gemv"):
        neutral_label = variant in {"split_k_gemv", "split_k_packed_k_major_gemv"}
        label = "(platform-neutral)" if neutral_label else "platform=generic"
        recipes[f"{_DENSE}/{variant}.py.jinja"] = TemplateRecipe(
            _GEMV, {"gemv_variant": variant, "gemv_label": label},
        )
    recipes[f"{_DENSE}/platforms/amd/split_k_n_packed_k_major_gemv.py.jinja"] = TemplateRecipe(
        _GEMV, {
            "gemv_variant": "split_k_n_packed_k_major_gemv", "gemv_label": "platform=amd",
            # The renderer proves the contiguous run before asserting it in
            # the kernel and plans prefetch only on supported hardware.
            "dense_matmul_weight_k_hint": True, "dense_matmul_weight_prefetch": True,
        },
    )
    return recipes
