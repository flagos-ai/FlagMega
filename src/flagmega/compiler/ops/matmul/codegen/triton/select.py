# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense projection matching, scheduling, and source recipes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from flagmega.abi.package.distribution import dense_matmul_distribution_contract
from flagmega.abi.package.vectorization import (
    vectorization_contract,
)
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.synthesizer import TemplateRecipe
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
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


def _projection_norm_match(context, node):
    hardware = getattr(context.target, "hardware", None)
    if (
        (hardware is not None and hardware.execution_model == "simd")
        or not context.is_reusable(node)
    ):
        return None
    return context.projection_norm_matches.get(node.id)


@register_triton_candidate_provider
class DenseMatmulCandidateProvider:
    op_names = frozenset({'math.matmul'})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext,
    ) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
        from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
            _configure_dense_implementation,
            _scalar_dtype,
        )

        if isinstance(context.module.node_map[node.inputs[1]].type, QuantizedTensorType):
            from flagmega.compiler.ops.matmul.codegen.triton.quantized.select import propose_quantized_matmul

            return propose_quantized_matmul(node, context)

        if node.op == "math.matmul":
            from flagmega.compiler.ops.matmul.codegen.triton.symbolic_matmul import propose_symbolic_matmul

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
            if mesh is not None and mesh.fixed_size == 1:
                out_t = logical_type(node.type)
                in_t = logical_type(context.module.node_map[node.inputs[0]].type)
                out_n = out_t.shape[-1].fixed_value if isinstance(out_t, TensorType) and out_t.shape[-1].is_fixed else 0
                in_k = in_t.shape[-1].fixed_value if isinstance(in_t, TensorType) and in_t.shape[-1].is_fixed else 0
                raw_impls = tuple(
                    impl for impl in context.implementations("dense_matmul", node=node)
                    if impl.variant == "warp_gemv"
                )
                multi_tile = len(raw_impls) > 1
                options = tuple(_configure_dense_implementation(
                                    context, implementation, vectorization_contract(node),
                                    dense_matmul_distribution_contract(node, context.module))
                                for implementation in raw_impls
                                if not multi_tile or out_n % implementation.parameters["tile_n"] == 0)
                if not options:
                    return None
                preferred = options[0].id
                if multi_tile:
                    from flagmega.contracts.hardware_model import PolicyThresholds

                    thresholds = (
                        getattr(getattr(context.target, "hardware", None), "policy_thresholds", None)
                        or PolicyThresholds()
                    )
                    wide_tile = thresholds.rounded_gemv_wide_tile
                    want_tile = (
                        wide_tile
                        if (
                            out_n >= thresholds.rounded_gemv_wide_min_n
                            and in_k <= thresholds.rounded_gemv_wide_max_k
                            and out_n % wide_tile == 0
                        )
                        else thresholds.rounded_gemv_default_tile
                    )
                    for opt in options:
                        if opt.parameters.get("tile_n") == want_tile:
                            preferred = opt.id
                            break
                default = (
                    preferred if multi_tile
                    else context.choose_default("dense_matmul", options, node=node, portable_fallback=preferred)
                )
                return TritonCandidateProposal(options, default)
            out_t = logical_type(node.type)
            if not (isinstance(out_t, TensorType) and _scalar_dtype(out_t) == DType.FLOAT32):
                return None
            if not any(
                impl.contract.get("prefill_rows") for impl in context.implementations("dense_matmul", node=node)
            ):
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
        for proposer in (_propose_router_warp_fma, _propose_contiguous_matmul, _propose_dense_mma, _propose_tiled_gemm):
            if (proposal := proposer(node, context, vector_contract, distribution_contract)) is not None:
                return proposal
        return self._propose_logical(
            node, context, vector_contract, distribution_contract
        )


    def _propose_logical(self, *args, **kwargs):
        from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_logical import _propose_logical

        return _propose_logical(*args, **kwargs)


def _mma_warps(bm: int, bn: int, warps: int) -> list[int]:
    reps = [bm // 16, bn // 8]
    layout = [1, 1]
    while layout[0] * layout[1] < warps:
        axis = int(reps[1] > reps[0])
        layout[axis] *= 2
        reps[axis] = max(1, reps[axis] // 2)
    return layout


def _propose_router_warp_fma(node, context, vector_contract, distribution_contract):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import select_scheduled_implementation
    from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
        _configure_dense_implementation,
        _scalar_dtype,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir.fusion.op_fusion import has_ops

    hardware = getattr(context.target, "hardware", None)
    if (
        hardware is None
        or node.attrs.get("transpose_a")
        or not node.attrs.get("transpose_b")
        or has_ops(node.attrs)
    ):
        return None
    lhs_t = logical_type(context.module.node_map[node.inputs[0]].type)
    rhs_t = logical_type(context.module.node_map[node.inputs[1]].type)
    out_t = logical_type(node.type)
    lhs_dtype = _scalar_dtype(lhs_t)
    rhs_dtype = _scalar_dtype(rhs_t)
    if (
        not (isinstance(lhs_t, TensorType) and isinstance(rhs_t, TensorType) and isinstance(out_t, TensorType))
        or lhs_t.rank != 2 or rhs_t.rank != 2 or out_t.rank != 2
        or lhs_dtype not in {DType.FLOAT32, DType.BFLOAT16}
        or rhs_dtype not in {DType.FLOAT32, DType.BFLOAT16}
        or lhs_dtype != rhs_dtype
        or _scalar_dtype(out_t) not in {DType.FLOAT32, DType.BFLOAT16}
    ):
        return None
    m_dim, k_dim = lhs_t.shape
    n_dim = out_t.shape[1]
    if not (k_dim.is_fixed and n_dim.is_fixed):
        return None
    m_max = m_dim.fixed_value if m_dim.is_fixed else (m_dim.maximum or 1)
    n, k = n_dim.fixed_value, k_dim.fixed_value
    if (k % 128 != 0 or not distribution_contract.get("all_broadcast", True)
            or (_scalar_dtype(out_t) != DType.FLOAT32 and n != 1)):
        return None
    candidates = context.implementations("dense_matmul", node=node)
    problem = ScheduleProblem("matmul", m=m_max, n=n, k=k, dtype=lhs_dtype)
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("kernel_scheme") == "router_warp_fma",
        allow_portable=False,
    )
    if impl is None or rule is None:
        return None
    rows = int(rule.candidate.tile_n)
    token_tile = int(rule.candidate.tile_m)
    work = -(-m_max // token_tile) * -(-n // rows)
    candidate = _configure_dense_implementation(
        context, impl, vector_contract, distribution_contract,
        semantic_parameters={
            "rows": rows,
            "tile_n": rows,
            "block_k": int(rule.candidate.tile_k),
            "token_tile": token_tile,
            "compute_num_warps": rows,
            "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
        },
    )
    return _proposal((candidate,))


def _propose_dense_mma(node, context, vector_contract, distribution_contract):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import select_scheduled_implementation
    from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
        _configure_dense_implementation,
        _scalar_dtype,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir.fusion.op_fusion import has_ops

    hardware = getattr(context.target, "hardware", None)
    if (
        hardware is None
        or node.attrs.get("transpose_a")
        or not node.attrs.get("transpose_b")
        or has_ops(node.attrs)
    ):
        return None
    lhs_t = logical_type(context.module.node_map[node.inputs[0]].type)
    rhs_t = logical_type(context.module.node_map[node.inputs[1]].type)
    out_t = logical_type(node.type)
    if (
        not (isinstance(lhs_t, TensorType) and isinstance(rhs_t, TensorType) and isinstance(out_t, TensorType))
        or lhs_t.rank != 2 or rhs_t.rank != 2 or out_t.rank != 2
        or _scalar_dtype(lhs_t) not in {DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16}
        or _scalar_dtype(rhs_t) not in {DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16}
        or _scalar_dtype(out_t) not in {DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16}
    ):
        return None
    m_dim, k_dim = lhs_t.shape
    n_dim = out_t.shape[1]
    if not (k_dim.is_fixed and n_dim.is_fixed):
        return None
    if _scalar_dtype(out_t) != DType.FLOAT32 and not (m_dim.is_fixed and k_dim.fixed_value % 16 != 0):
        return None
    m_max = m_dim.fixed_value if m_dim.is_fixed else (m_dim.maximum or 1)
    n, k = n_dim.fixed_value, k_dim.fixed_value
    if not distribution_contract.get("all_broadcast", True):
        return None
    candidates = context.implementations("dense_matmul", node=node)
    problem = ScheduleProblem("matmul", m=m_max, n=n, k=k, dtype=_scalar_dtype(out_t))
    impl, rule = select_scheduled_implementation(
        hardware, candidates, problem,
        predicate=lambda c: c.contract.get("kernel_scheme") == "dense_mma",
        allow_portable=False,
    )
    if impl is None or rule is None:
        return None
    sm_count = max(1, int(getattr(getattr(hardware, "compute", None), "count", 36)))
    tile_m = int(rule.candidate.tile_m)
    tile_n = int(rule.candidate.tile_n)
    max_tiles = -(-m_max // tile_m) * (n if n < 16 else -(-n // tile_n))
    work = min(sm_count * 4, max(1, max_tiles))
    candidate = _configure_dense_implementation(
        context, impl, vector_contract, distribution_contract,
        semantic_parameters={
            "tile_m": tile_m,
            "tile_n": tile_n,
            "tile_k": int(rule.candidate.tile_k),
            "num_stages": int(rule.candidate.num_stages),
            "compute_num_warps": int(rule.candidate.num_warps),
            "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
        },
    )
    return _proposal((candidate,))


def _propose_contiguous_matmul(node, context, vector_contract, distribution_contract):
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
    from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
        _configure_dense_implementation,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule
    from flagmega.ir import DistributedType, QuantizedTensorType, TensorLayout
    from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

    if context.codegen_backend not in (None, "triton"):
        return None
    implementations = tuple(
        item for item in context.implementations("dense_matmul", node=node)
        if item.contract.get("kernel_scheme") == "contiguous_dense"
    )
    if not implementations:
        return None
    hardware = getattr(context.target, "hardware", None)
    if hardware is None:
        return None
    mesh = effective_execution_mesh(context.module, node)
    if (
        node.attrs.get("transpose_a") or not node.attrs.get("transpose_b")
        or node.attrs.get("round_product") or node.attrs.get("reduction_order", "relaxed") != "relaxed"
        or mesh is None or mesh.fixed_size != 1
    ):
        return None
    types = tuple(context.module.node_map[value].type for value in node.inputs) + (node.type,)
    for value_type in types:
        if isinstance(value_type, QuantizedTensorType):
            return None
        value = tensor_of(value_type)
        if value.dtype != DType.BFLOAT16 or value.layout != TensorLayout() or not all(d.is_fixed for d in value.shape):
            return None
        if isinstance(value_type, DistributedType) and not all_broadcast(value_type):
            return None
    m, n = (d.fixed_value for d in tensor_of(node.type).shape)
    _, k = (d.fixed_value for d in tensor_of(types[0]).shape)
    if m < 1 or n % 8 or k % 16:
        return None
    rule = lookup_schedule_rule(
        hardware, ScheduleProblem("matmul", m=m, n=n, k=k, dtype=DType.BFLOAT16),
        variant=implementations[0].variant,
    )
    if rule is None:
        return None
    c = rule.candidate
    params = dict(
        tile_m=c.tile_m, tile_n=c.tile_n, tile_k=c.tile_k,
        num_warps=c.num_warps, mma_warps=_mma_warps(c.tile_m, c.tile_n, c.num_warps),
    )
    candidate = _configure_dense_implementation(
        context, implementations[0], vector_contract, distribution_contract, semantic_parameters=params,
    )
    return TritonCandidateProposal((candidate,), candidate.id)


def _propose_tiled_gemm(node, context, vector_contract, distribution_contract):
    from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import select_scheduled_implementation
    from flagmega.compiler.ops.matmul.codegen.triton.dense_matmul.dense_predicates import (
        _configure_dense_implementation,
    )
    from flagmega.compiler.ops.matmul.codegen.triton.quantized.schedule import bind_mma_schedule
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.ir import DistributedType, QuantizedTensorType, TensorLayout
    from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of

    if context.codegen_backend not in (None, "triton"):
        return None
    hardware = getattr(context.target, "hardware", None)
    if hardware is None or hardware.execution_model == "simd":
        return None
    if (
        node.op != "math.matmul"
        or node.attrs.get("transpose_a")
        or node.attrs.get("round_product")
        or node.attrs.get("reduction_order", "relaxed") != "relaxed"
        or distribution_contract["kind"] != "canonical"
        or vector_contract["kind"] != "scalar"
    ):
        return None
    mesh = effective_execution_mesh(context.module, node)
    if mesh is not None and mesh.fixed_size != 1 and mesh.kind is not ExecutionMeshKind.DYNAMIC:
        return None
    implementations = tuple(
        item for item in context.implementations("dense_matmul", node=node)
        if item.contract.get("kernel_scheme") == "tiled_gemm"
    )
    if not implementations:
        return None
    types = tuple(context.module.node_map[value].type for value in node.inputs) + (node.type,)
    tensors = []
    for value_type in types:
        if isinstance(value_type, QuantizedTensorType):
            return None
        if isinstance(value_type, DistributedType) and (
            not all_broadcast(value_type) or any(size != 1 for size in value_type.placement.hierarchy)
        ):
            return None
        value = tensor_of(value_type)
        if value.rank != 2 or value.layout != TensorLayout():
            return None
        tensors.append(value)
    lhs, rhs, out = tensors
    if lhs.shape[0].is_fixed:
        return None
    if not (lhs.shape[1].is_fixed and rhs.shape[0].is_fixed and rhs.shape[1].is_fixed and out.shape[1].is_fixed):
        return None
    if lhs.dtype != rhs.dtype or lhs.dtype not in {DType.FLOAT32, DType.BFLOAT16, DType.FLOAT16}:
        return None
    if out.dtype not in {lhs.dtype, DType.FLOAT32}:
        return None
    tokens = out.shape[0]
    width = out.shape[1].fixed_value
    k = lhs.shape[1].fixed_value
    m_max = tokens.maximum or 1
    problem = ScheduleProblem("matmul", m=m_max, n=width, k=k, dtype=lhs.dtype)
    impl, rule = select_scheduled_implementation(hardware, implementations, problem, allow_portable=False)
    if impl is None or rule is None:
        return None
    bound = bind_mma_schedule(impl, rule, tokens, width, k, {})
    if bound is None:
        return None
    chosen, work, variant_params = bound
    params = {
        **variant_params,
        "tile_n": variant_params["mma_tile_n"],
        "task_mapping": TaskLaunchRecipe(work, 1, "ordinary").to_data(),
    }
    candidate = _configure_dense_implementation(
        context, chosen, vector_contract, distribution_contract, semantic_parameters=params,
    )
    return TritonCandidateProposal((candidate,), candidate.id)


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
    return recipes


from flagmega.compiler.core.codegen.triton.templates import register_triton_template_recipes  # noqa: E402

register_triton_template_recipes(template_recipes())
