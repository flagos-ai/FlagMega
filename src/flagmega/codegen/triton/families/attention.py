# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged attention admission and portable rotary and cache-update schedules."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING

from flagmega.codegen.triton.implementation import TritonImplementation
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, DType, Node, RefType
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    effective_execution_mesh,
)
from flagmega.ir.schemas.paged_attention_layout import direct_paged_attention_supported
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of

if TYPE_CHECKING:
    from flagmega.codegen.triton.families.microkernel.core import TIRMicroKernelContext, TIRMicroKernelProposal
    from flagmega.codegen.triton.families.selection.core import TritonCandidateContext, TritonCandidateProposal


class AttentionPrimitiveSemanticTIRCandidateProvider:
    """Keep attention decomposition semantic until microkernel selection.

    The graph has already been schema-checked by each operation definition.
    This provider intentionally contributes no physical schedule parameters;
    targets may implement the same semantic operations with different kernel
    families without changing importer, rewrite, or pass behavior.
    """

    op_names = frozenset({
        'nn.rotary_embedding', 'nn.rope', 'nn.paged_attention', 'nn.scaled_dot_product_attention',
        'nn.update_paged_attention_kv_cache',
    })

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext | None,
    ) -> TritonCandidateProposal | None:
        from flagmega.codegen.triton.families.selection.core import TritonCandidateProposal, propose_ragged

        if node.op not in self.op_names or node.attrs.get("cache_kind") == "index":
            return None
        if context is not None and (prefill := _propose_multi_token_task(node, context)) is not None:
            return prefill
        if context is not None and node.op == "nn.rotary_embedding":
            source = context.module.node_map[node.inputs[1]].type
            if not isinstance(source, RefType):
                return propose_ragged(node, context, "rotary_positions", tensor_of(source).shape[0])
        if node.op == "nn.rope":
            if context is None:
                return None
            value = tensor_of(context.module.node_map[node.inputs[0]].type)
            return propose_ragged(node, context, "rope", value.shape[0])
        if node.op == "nn.scaled_dot_product_attention":
            if context is None:
                return None
            return _propose_sdpa(node, context)
        if node.op == "nn.paged_attention":
            if context is None or not direct_paged_attention_supported(node, context.module):
                return None
            if context.codegen_backend == "cpp":
                return _native_paged_attention(node, context)
            query = tensor_of(context.module.node_map[node.inputs[0]].type)
            seq, head = (node.attrs["layout"].index(axis) for axis in ("seq", "head"))
            flash = _propose_flash_paged_attention(node, context, query, seq, head)
            if flash is not None:
                return flash
            candidates = tuple(
                impl for impl in context.implementations("ragged_paged_attention", node=node)
                if impl.variant in ("portable", "local")
            )
            work = query.shape[seq] * query.shape[head].fixed_value
            return propose_ragged(node, context, "ragged_paged_attention", work, implementations=candidates or None)
        if context is not None and node.op == "nn.update_paged_attention_kv_cache":
            state = context.module.node_map[node.inputs[1]].type
            if is_ragged_paged_type(state):
                return propose_ragged(node, context, "ragged_kv_update", dict(state.fields)["slot_mapping"].shape[0])
        candidate = Candidate(f"semantic.{node.op}", {}, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )


def _propose_sdpa(node, context):
    from flagmega.codegen.triton.families.selection.core import propose_ragged
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule
    from flagmega.ir.types.dim_expr import ceil_div

    query = tensor_of(context.module.node_map[node.inputs[0]].type)
    tokens_dim, heads_dim, head_dim_val = query.shape[0], query.shape[1], query.shape[2]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    head_dim = head_dim_val.fixed_value
    candidates = context.implementations("sdpa", node=node)
    by_variant = {impl.variant: impl for impl in candidates}
    flash_impl = next(
        (impl for impl in candidates if impl.contract.get("kernel_scheme") == "flash_attention"), None,
    )
    hardware = getattr(context.target, "hardware", None)
    legal: list[str] = []
    if (
        flash_impl is not None
        and hardware is not None
        and (
            flash_impl.contract.get("requires_feature") is None
            or hardware.supports(flash_impl.contract["requires_feature"])
        )
        and query.dtype == DType.BFLOAT16
        and head_dim >= 32
        and head_dim % 16 == 0
    ):
        legal.append(flash_impl.variant)
    for impl in candidates:
        if impl.variant in ("local", "portable"):
            legal.append(impl.variant)
    rule = (
        lookup_schedule_rule(
            hardware,
            ScheduleProblem("attention", m=m_max, n=head_dim, k=head_dim, dtype=query.dtype),
            allowed_variants=legal,
        )
        if hardware is not None and legal
        else None
    )
    if flash_impl is not None and rule is not None and rule.variant == flash_impl.variant:
        bm = rule.candidate.tile_m
        bn = rule.candidate.tile_n
        tiles_d = -(-head_dim // 128) if head_dim > 256 else 1
        work = ceil_div(tokens_dim, bm) * (heads_dim.fixed_value * tiles_d)
        return propose_ragged(
            node, context, "sdpa", work,
            implementations=(by_variant[flash_impl.variant],),
            semantic_parameters={
                "flash_tile_m": bm,
                "flash_tile_n": bn,
                "compute_num_warps": rule.candidate.num_warps,
                "flash_num_stages": 1 if head_dim > 256 else rule.candidate.num_stages,
            },
        )
    fallback = tuple(impl for impl in candidates if impl.variant in ("local", "portable")) or candidates
    return propose_ragged(node, context, "sdpa", tokens_dim * heads_dim.fixed_value, implementations=fallback)


def _propose_flash_paged_attention(node, context, query, seq_axis, head_axis):
    from flagmega.codegen.triton.families.selection.core import propose_ragged
    from flagmega.contracts.schedule_solver import ScheduleProblem
    from flagmega.contracts.schedule_tuning import lookup_schedule_rule
    from flagmega.ir.types.dim_expr import ceil_div

    hardware = getattr(context.target, "hardware", None)
    if hardware is None:
        return None
    if len(node.inputs) > 3 or node.attrs.get("softmax_traversal") == "reverse":
        return None
    all_impls = context.implementations("ragged_paged_attention", node=node)
    flash_impl = next(
        (impl for impl in all_impls if impl.contract.get("kernel_scheme") == "flash_attention"), None,
    )
    if flash_impl is None:
        return None
    req = flash_impl.contract.get("requires_feature")
    if req is not None and not hardware.supports(req):
        return None
    state_type = context.module.node_map[node.inputs[1]].type
    if not is_ragged_paged_type(state_type):
        return None
    config = paged_attention_state_config_from_type(state_type)
    tokens_dim = query.shape[seq_axis]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    dim_axis = node.attrs["layout"].index("dim")
    head_dim = query.shape[dim_axis].fixed_value
    if (
        config.num_seqs.maximum != 1
        or config.cache_dtype != DType.BFLOAT16
        or head_dim not in (64, 128, 256)
    ):
        return None
    legal = [
        flash_impl.variant,
        *(impl.variant for impl in all_impls if impl.variant in ("local", "portable")),
    ]
    rule = lookup_schedule_rule(
        hardware,
        ScheduleProblem("attention", m=m_max, n=head_dim, k=head_dim, dtype=DType.BFLOAT16),
        allowed_variants=legal,
    )
    if rule is None or rule.variant != flash_impl.variant:
        return None
    bm = rule.candidate.tile_m
    bn = rule.candidate.tile_n
    if config.block_size % bn != 0:
        return None
    work = ceil_div(tokens_dim, bm) * query.shape[head_axis].fixed_value
    return propose_ragged(
        node, context, "ragged_paged_attention", work,
        implementations=(flash_impl,),
        semantic_parameters={
            "flash_tile_m": bm,
            "flash_tile_n": bn,
            "compute_num_warps": rule.candidate.num_warps,
            "flash_num_stages": rule.candidate.num_stages,
        },
    )


def _native_paged_attention(node, context):
    from flagmega.codegen.triton.families.selection.core import _proposal

    state = context.module.node_map[node.inputs[1]].type
    if (context.codegen_backend != "cpp" or len(node.inputs) != 3
            or is_ragged_paged_type(state) or node.attrs["layout"] != ("seq", "head", "dim")):
        return None
    implementation = context.implementation_model.implementation("tir.ragged_paged_attention.cpu_native")
    return None if implementation is None else _proposal((context.configure_implementation(implementation),))


_PREFILL_FAMILIES = {
    'nn.rotary_embedding': 'rotary_embedding',
    'nn.update_paged_attention_kv_cache': 'update_paged_attention_kv_cache',
}


def _propose_multi_token_task(node, context):
    from flagmega.codegen.triton.families.selection.core import propose_ragged

    family = _PREFILL_FAMILIES.get(node.op)
    if (family is not None and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()
            and (prefill := context.implementations(family, node=node, multi_token_task=True))
            and (work := prefill[0].prefill_task_work(node, context.module))):
        params = {}
        if (family in ("update_paged_attention_kv_cache",)
                and is_transactional_verify(context.module.metadata)
                and is_bounded_rows(
                    tensor_of(context.module.node_map[node.inputs[0]].type).shape[0], max_rows=MAX_SMALL_T,
                )):
            params["verify_parallel_rows"] = True
        return propose_ragged(node, context, family, work[0], tile=work[1], implementations=prefill,
                              semantic_parameters=params)
    return None


def attention_prefill_work(node, module, *, require_bf16_unpooled=False):
    family = _PREFILL_FAMILIES[node.op]
    inputs = tuple(module.node_map[i].type for i in node.inputs)
    shape = tensor_of(inputs[0]).shape
    attrs = node.attrs
    if attrs.get("layout", ("seq", "head", "dim")) != ("seq", "head", "dim"):
        return None
    tokens = shape[0]

    state = inputs[1]
    if not isinstance(state, RefType) or is_ragged_paged_type(state):
        return None
    config = paged_attention_state_config_from_type(state)
    if config.cache_dtype not in (DType.BFLOAT16, DType.UINT8) or config.block_size != 256:
        return None
    if require_bf16_unpooled and (config.cache_dtype != DType.BFLOAT16 or config.pooled_ratio is not None):
        return None
    if (config.pooled_ratio == 4 and is_transactional_verify(module.metadata)
            and family == "update_paged_attention_kv_cache"):
        if is_bounded_rows(tokens, max_rows=MAX_SMALL_T):
            return tokens, 1
        return 1, 1
    if family == "rotary_embedding":
        return tokens * (attrs["head_dim"] // (2 if attrs.get("compact") else 1)), 128
    return tokens, 1


_FAMILY_BY_OP = {
    'nn.rotary_embedding': 'rotary_embedding',
    'nn.update_paged_attention_kv_cache': 'update_paged_attention_kv_cache',
}

_ARITY_BY_OP = {'nn.rotary_embedding': (2, 2), 'nn.update_paged_attention_kv_cache': (4, 1)}


class AttentionPrimitiveMicroKernelProvider:
    """Resolve attention semantics through an injected implementation model."""

    op_names = frozenset(_FAMILY_BY_OP)

    def propose(
        self, context: TIRMicroKernelContext
    ) -> TIRMicroKernelProposal | None:
        from flagmega.codegen.triton.families.microkernel.core import TIRMicroKernelProposal

        dispatch = context.dispatch
        operation = dispatch.semantic_op
        family = _FAMILY_BY_OP.get(operation)
        if family is None:
            return None
        _validate_arity(
            operation,
            dispatch.arguments,
            dispatch.outputs,
        )
        _validate_semantic_contract(operation, dispatch.semantic_attrs)
        implementations = tuple(
            impl for impl in context.implementations(family) if not impl.contract.get("multi_token_task")
        )
        if not implementations:
            raise CodegenError(
                f"Implementation model {context.implementation_model.name!r} has no "
                f"implementation for semantic op {operation!r}."
            )
        local = tuple(value for value in implementations if value.contract.get("single_owner_ordinary"))
        if local:
            from flagmega.ir.schemas.execution_mesh import effective_execution_mesh

            callers = tuple(node for node in context.module.nodes
                            if node.op == "tir.call" and node.attrs.get("callee") == context.function.name)
            if callers and all(node.metadata.get("kernel_program_kind") == "ordinary"
                               and (mesh := effective_execution_mesh(context.module, node)) is not None
                               and mesh.fixed_size == 1 and mesh.mapping == "row_major" for node in callers):
                implementations = local
            else:
                implementations = tuple(value for value in implementations if value not in local)
        candidates = tuple(context.candidate(value) for value in implementations)
        return TIRMicroKernelProposal(
            candidates,
            context.choose_default(family, candidates, function=context.function),
        )


def _validate_arity(
    operation: str,
    arguments: tuple[str, ...],
    outputs: tuple[str, ...],
) -> None:
    expected_arguments, expected_outputs = _ARITY_BY_OP[operation]
    argument_count_matches = len(arguments) == expected_arguments
    if operation == "nn.rotary_embedding":
        argument_count_matches = len(arguments) in (2, 3)
    if not argument_count_matches or len(outputs) != expected_outputs:
        raise CodegenError(
            f"Semantic op {operation!r} requires {expected_arguments} arguments and "
            f"{expected_outputs} outputs, got {len(arguments)} and {len(outputs)}."
        )


def _validate_semantic_contract(
    operation: str, attrs: Mapping[str, object]
) -> None:
    if operation == "nn.rotary_embedding":
        head_dim = _positive_int(attrs, "head_dim", operation)
        if head_dim % 2:
            raise CodegenError("RotaryEmbedding head_dim must be even.")
        _positive_real(attrs, "theta", operation)
        _positive_real(attrs, "attention_scaling", operation)
        return
    if operation == "nn.update_paged_attention_kv_cache":
        if attrs.get("cache_kind") not in {"key", "value"}:
            raise CodegenError("Paged-attention cache_kind must be key or value.")
        _attention_layout(attrs, operation)
        return
    raise CodegenError(f"Unknown attention semantic op {operation!r}.")


def _attention_layout(
    attrs: Mapping[str, object], operation: str
) -> tuple[str, str, str]:
    value = attrs.get("layout")
    if not isinstance(value, (tuple, list)):
        raise CodegenError(f"Semantic op {operation!r} requires an attention layout.")
    layout = tuple(str(axis) for axis in value)
    if len(layout) != 3 or set(layout) != {"seq", "head", "dim"}:
        raise CodegenError(
            f"Semantic op {operation!r} has invalid attention layout {layout!r}."
        )
    return layout


def _positive_int(
    attrs: Mapping[str, object], name: str, operation: str
) -> int:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CodegenError(
            f"Semantic op {operation!r} requires positive integer {name}."
        )
    return value


def _positive_real(
    attrs: Mapping[str, object], name: str, operation: str
) -> float:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, Real) or value <= 0:
        raise CodegenError(
            f"Semantic op {operation!r} requires positive real {name}."
        )
    return float(value)


def portable_attention_implementations() -> tuple[TritonImplementation, ...]:
    """Return decode implementations for the decomposed attention primitives."""

    portable = {"portable_triton": True}
    return (
        TritonImplementation(
            "tir.rope.portable",
            "rope",
            "portable",
            {},
            contract={"standalone_tasks": True},
            facts=portable,
        ),
        TritonImplementation(
            "tir.rotary_embedding.decode",
            "rotary_embedding",
            "decode",
            {"elements_per_program": 128},
            {},
            facts=portable,
        ),
        TritonImplementation(
            "tir.update_paged_attention_kv_cache.decode",
            "update_paged_attention_kv_cache",
            "decode",
            {"elements_per_program": 128},
            {},
            requires=("cooperative_grid", "grid_sync"),
            facts={**portable, "internal_grid_barriers": 1},
        ),
    )


def portable_attention_preferences() -> Mapping[str, tuple[str, ...]]:
    """Return deterministic fallbacks for the portable attention families."""

    return {
        "rope": ("tir.rope.portable",),
        "rotary_embedding": ("tir.rotary_embedding.decode",),
        "update_paged_attention_kv_cache": (
            "tir.update_paged_attention_kv_cache.decode",
        ),
    }
