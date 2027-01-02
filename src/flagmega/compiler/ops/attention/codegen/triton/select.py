# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Paged attention admission and portable rotary and cache-update schedules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from numbers import Real
from os import environ
from typing import TYPE_CHECKING

from flagmega.compiler.core.codegen.triton.families.microkernel.core import register_triton_microkernel_provider
from flagmega.compiler.core.codegen.triton.families.selection.core import (
    register_transactional_verify_family,
    register_triton_candidate_provider,
)
from flagmega.compiler.ops.attention.codegen.triton.decode_tasks import (
    normalized_value_parts,
    prepare_cooperative_decode,
    propose_decode_tasks,
)
from flagmega.compiler.ops.attention.codegen.triton.paged import (
    propose_flash_paged_attention,
    propose_gqa_decode_paged_attention,
)
from flagmega.compiler.ops.attention.codegen.triton.sparse_attention import propose_indexed_paged_attention
from flagmega.errors import CodegenError
from flagmega.ir import Candidate, DType, Node, RefType, VectorType
from flagmega.ir.schemas.execution_mesh import ExecutionMesh, effective_execution_mesh
from flagmega.ir.schemas.paged_attention_layout import direct_paged_attention_supported
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of

if TYPE_CHECKING:
    from flagmega.compiler.core.codegen.triton.families.microkernel.core import (
        TIRMicroKernelContext,
        TIRMicroKernelProposal,
    )
    from flagmega.compiler.core.codegen.triton.families.selection.core import (
        TritonCandidateContext,
        TritonCandidateProposal,
    )


def _enable_tree_verify(params, _metadata):
    if environ.get("FLAGMEGA_DSPARK_TREE_VERIFY", "1") != "0":
        params["tree_verify_enabled"] = True


register_transactional_verify_family("ragged_paged_attention", "rotary_embedding", modifier=_enable_tree_verify)


@register_triton_candidate_provider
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

    prepare_distribution_domains = staticmethod(prepare_cooperative_decode)

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext | None,
    ) -> TritonCandidateProposal | None:
        from flagmega.compiler.core.codegen.triton.families.selection.core import (
            TritonCandidateProposal,
            propose_ragged,
        )

        if node.op not in self.op_names:
            return None
        if context is not None and (prefill := _propose_multi_token_task(node, context)) is not None:
            return prefill
        if node.attrs.get("cache_kind") == "index":
            return None
        if context is not None and node.op == "nn.rotary_embedding":
            source = context.module.node_map[node.inputs[1]].type
            if not isinstance(source, RefType):
                return propose_decode_tasks(node, context, "rotary_positions", tensor_of(source).shape[0])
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
            return _propose_paged_attention(node, context)
        if context is not None and node.op == "nn.update_paged_attention_kv_cache":
            state = context.module.node_map[node.inputs[1]].type
            if is_ragged_paged_type(state):
                tokens = dict(state.fields)["slot_mapping"].shape[0]
                return propose_decode_tasks(node, context, "ragged_kv_update", tokens)
        semantic_params = (
            {"transactional_verify": True}
            if context is not None
            and node.op == "nn.update_paged_attention_kv_cache"
            and is_transactional_verify(context.module.metadata)
            else {}
        )
        candidate = Candidate(f"semantic.{node.op}", semantic_params, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )

def _propose_paged_attention(node, context):
    if context is None or not direct_paged_attention_supported(node, context.module):
        return None
    state = context.module.node_map[node.inputs[1]].type
    config = paged_attention_state_config_from_type(state)
    if context.codegen_backend == "cpp":
        if config.kv_quant == "fp8_e4m3":
            return None
        return _native_paged_attention(node, context)
    query = tensor_of(context.module.node_map[node.inputs[0]].type)
    seq, head = (node.attrs["layout"].index(axis) for axis in ("seq", "head"))
    if (indexed := propose_indexed_paged_attention(node, context, query, seq, head)) is not None:
        return indexed
    gqa_decode = propose_gqa_decode_paged_attention(node, context, query, seq, head)
    if gqa_decode is not None:
        return gqa_decode
    flash = propose_flash_paged_attention(node, context, query, seq, head)
    if flash is not None:
        return flash
    q_dtype = query.dtype.elem_type if isinstance(query.dtype, VectorType) else query.dtype
    if (
        len(node.inputs) == 3
        and node.attrs.get("layout") == ("seq", "head", "dim")
        and node.attrs.get("probability_rounding") != "online_bf16"
        and context.module.metadata.get("single_gpu_ordinary_decode") is True
        and context.module.metadata.get("nvidia_pdl") is True
        and context.module.metadata.get("numerical_contract") is None
        and query.shape[seq].value == 1
        and q_dtype is DType.BFLOAT16
        and config.is_singleton_ragged
        and config.cache_dtype is DType.BFLOAT16
        and config.kv_quant is None
        and config.head_dim == 64
        and config.block_size >= 64
        and query.shape[head].fixed_value >= 16
        and query.shape[head].fixed_value >= config.num_kv_heads
        and query.shape[head].fixed_value % config.num_kv_heads == 0
    ):
        pdl_impl = next(
            (impl for impl in context.implementations("ragged_paged_attention", node=node)
             if impl.variant == "pdl_decode"),
            None,
        )
        if pdl_impl is not None:
            return propose_decode_tasks(
                node, context, "ragged_paged_attention", query.shape[seq],
                implementations=(pdl_impl,), heads=query.shape[head].fixed_value,
            )
    candidates = tuple(
        impl for impl in context.implementations("ragged_paged_attention", node=node)
        if impl.variant == "portable" or (impl.variant == "local" and config.kv_quant != "fp8_e4m3")
    )
    params = {"normalized_value_parts": normalized_value_parts(node, context, query, seq, candidates)}
    hardware = getattr(context.target, "hardware", None)
    if hardware is not None and candidates:
        from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
            select_scheduled_implementation,
        )
        from flagmega.contracts.schedule_solver import ScheduleProblem

        tokens_dim = query.shape[seq]
        m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
        head_dim = query.shape[node.attrs["layout"].index("dim")].fixed_value
        _, rule = select_scheduled_implementation(
            hardware,
            candidates,
            ScheduleProblem("attention", m=m_max, n=head_dim, k=head_dim, dtype=query.dtype),
        )
        if rule is not None and rule.candidate.tile_n > 0:
            params["tile_kv"] = int(rule.candidate.tile_n)
    return propose_decode_tasks(
        node, context, "ragged_paged_attention", query.shape[seq], implementations=candidates,
        heads=query.shape[head].fixed_value * params["normalized_value_parts"], parameters=params,
    )


def _propose_sdpa(node, context):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged
    from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
        implementation_matches_hardware,
        is_portable_variant,
        select_scheduled_implementation,
    )
    from flagmega.compiler.ops.attention.codegen.triton.schedule import (
        bind_flash_attention_schedule,
        bind_prefix_split_schedule,
        resolve_sdpa_dispatch,
    )
    from flagmega.contracts.schedule_solver import ScheduleProblem

    query = tensor_of(context.module.node_map[node.inputs[0]].type)
    key = tensor_of(context.module.node_map[node.inputs[1]].type)
    tokens_dim, heads_dim, head_dim_val = query.shape[0], query.shape[1], query.shape[2]
    m_max = tokens_dim.fixed_value if tokens_dim.is_fixed else (tokens_dim.maximum or 1)
    head_dim = head_dim_val.fixed_value
    has_prefix, has_prefix_bounds = len(node.inputs) >= 5, len(node.inputs) >= 6
    static_seq = (
        tokens_dim.is_fixed and key.shape[0].is_fixed
        and (not has_prefix or tensor_of(context.module.node_map[node.inputs[3]].type).shape[0].is_fixed)
    )
    candidates = context.implementations("sdpa", node=node)
    hardware = getattr(context.target, "hardware", None)
    if has_prefix_bounds:
        for candidate in candidates:
            if not implementation_matches_hardware(candidate, hardware, dtype=query.dtype, head_dim=head_dim):
                continue
            params = bind_prefix_split_schedule(
                candidate, query, key, static_seq=static_seq, causal=bool(node.attrs.get("causal", False)),
            )
            if params is not None:
                isolated = replace(candidate, facts={**candidate.facts, "isolated_launch": True})
                return propose_ragged(node, context, "sdpa", 1, implementations=(isolated,),
                                      semantic_parameters=params)
    impl, rule = select_scheduled_implementation(
        hardware,
        candidates,
        ScheduleProblem("attention", m=m_max, n=head_dim, k=head_dim, dtype=query.dtype, fusion_role="sdpa"),
        predicate=lambda c: (
            c.contract.get("kernel_scheme") == "flash_attention"
            and implementation_matches_hardware(c, hardware, dtype=query.dtype, head_dim=head_dim)
            and (not has_prefix or head_dim <= int(c.contract.get("max_prefix_head_dim", 256)))
        ),
    )
    if impl is not None and rule is not None and not is_portable_variant(impl.variant):
        bound_impl, work, params = bind_flash_attention_schedule(
            impl, rule, tokens_dim, heads_dim.fixed_value, head_dim,
        )
        dispatch = resolve_sdpa_dispatch(
            bound_impl, params, dtype=query.dtype, head_dim=head_dim,
            static_seq=static_seq, has_prefix=has_prefix, has_prefix_bounds=has_prefix_bounds,
            causal=bool(node.attrs.get("causal", False)),
            precision=str(node.attrs.get("precision", "default")),
        )
        params = {**params, "sdpa_dispatch": dispatch}
        return propose_ragged(node, context, "sdpa", work, implementations=(bound_impl,), semantic_parameters=params)
    fallback = tuple(impl for impl in candidates if is_portable_variant(impl.variant)) or candidates
    return propose_ragged(node, context, "sdpa", tokens_dim * heads_dim.fixed_value, implementations=fallback)


def _native_paged_attention(node, context):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal

    state = context.module.node_map[node.inputs[1]].type
    if (context.codegen_backend != "cpp" or len(node.inputs) != 3
            or is_ragged_paged_type(state) or node.attrs["layout"] != ("seq", "head", "dim")
            or paged_attention_state_config_from_type(state).kv_quant is not None):
        return None
    implementation = context.implementation_model.implementation("tir.ragged_paged_attention.cpu_native")
    return None if implementation is None else _proposal((context.configure_implementation(implementation),))


_PREFILL_FAMILIES = {
    'nn.rotary_embedding': 'rotary_embedding',
    'nn.update_paged_attention_kv_cache': 'update_paged_attention_kv_cache',
}


def _propose_multi_token_task(node, context):
    from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

    family = _PREFILL_FAMILIES.get(node.op)
    mesh = effective_execution_mesh(context.module, node)
    if (family is not None
            and mesh in (None, ExecutionMesh.fixed((1,)), ExecutionMesh.dynamic())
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
        return tokens * (attrs["head_dim"] // (2 if attrs.get("compact") and not attrs.get("packed") else 1)), 128
    return tokens, 1


_FAMILY_BY_OP = {
    'nn.rotary_embedding': 'rotary_embedding',
    'nn.update_paged_attention_kv_cache': 'update_paged_attention_kv_cache',
}

_ARITY_BY_OP = {'nn.rotary_embedding': (2, 2), 'nn.update_paged_attention_kv_cache': (4, 1)}


@register_triton_microkernel_provider
class AttentionPrimitiveMicroKernelProvider:
    """Resolve attention semantics through an injected implementation model."""

    op_names = frozenset(_FAMILY_BY_OP)

    def propose(
        self, context: TIRMicroKernelContext
    ) -> TIRMicroKernelProposal | None:
        from flagmega.compiler.core.codegen.triton.families.microkernel.core import TIRMicroKernelProposal

        dispatch = context.dispatch
        operation = dispatch.semantic_op
        family = _FAMILY_BY_OP.get(operation)
        if family is None:
            return None
        _validate_arity(
            operation,
            dispatch.arguments,
            dispatch.outputs,
            dispatch.semantic_attrs,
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
        if family == "rotary_embedding" and is_transactional_verify(context.module.metadata):
            tree_params = {}
            _enable_tree_verify(tree_params, context.module.metadata)
            candidates = tuple(replace(value, parameters={**value.parameters, **tree_params}) for value in candidates)
        return TIRMicroKernelProposal(
            candidates,
            context.choose_default(family, candidates, function=context.function),
        )


def _validate_arity(
    operation: str,
    arguments: tuple[str, ...],
    outputs: tuple[str, ...],
    attrs: Mapping[str, object],
) -> None:
    expected_arguments, expected_outputs = _ARITY_BY_OP[operation]
    argument_count_matches = len(arguments) == expected_arguments
    if operation == "nn.rotary_embedding":
        argument_count_matches = len(arguments) in (2, 3)
        expected_outputs = 1 if attrs.get("packed") else 2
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


def _attention_layout(attrs: Mapping[str, object], operation: str) -> tuple[str, str, str]:
    value = attrs.get("layout")
    if not isinstance(value, (tuple, list)):
        raise CodegenError(f"Semantic op {operation!r} requires an attention layout.")
    layout = tuple(str(axis) for axis in value)
    if len(layout) != 3 or set(layout) != {"seq", "head", "dim"}:
        raise CodegenError(f"Semantic op {operation!r} has invalid attention layout {layout!r}.")
    return layout


def _positive_int(attrs: Mapping[str, object], name: str, operation: str) -> int:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CodegenError(f"Semantic op {operation!r} requires positive integer {name}.")
    return value


def _positive_real(attrs: Mapping[str, object], name: str, operation: str) -> float:
    value = attrs.get(name)
    if isinstance(value, bool) or not isinstance(value, Real) or value <= 0:
        raise CodegenError(f"Semantic op {operation!r} requires positive real {name}.")
    return float(value)


from flagmega.compiler.core.codegen.triton.implementation import register_prefill_work_calculator  # noqa: E402
from flagmega.compiler.ops.attention.codegen.triton.platforms import (  # noqa: E402, F401
    template_context as _template_context,
)


@register_prefill_work_calculator(
    "qsa_indexer", "dsa_paged_attention", "rotary_embedding", "rms_norm_rope",
    "update_paged_attention_kv_cache", "update_paged_attention_kv_cache_pair",
    "dsa_indexer", "qkv_rope_with_cache", "ragged_paged_attention", "ragged_kv_update",
)
def _attention_prefill_task_work(impl, node, module):
    req = bool(impl.contract.get("require_bf16_unpooled", False))
    return attention_prefill_work(node, module, require_bf16_unpooled=req)
