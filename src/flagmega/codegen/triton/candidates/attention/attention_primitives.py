# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Target-independent semantic TIR proposals for decomposed attention ops."""

from __future__ import annotations

from flagmega.codegen.triton.candidates.core import (
    TritonCandidateContext,
    TritonCandidateProposal,
    propose_ragged,
)
from flagmega.ir import Candidate, DType, Node, RefType
from flagmega.ir.schemas.execution_mesh import (
    ExecutionMesh,
    effective_execution_mesh,
)
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type, paged_attention_state_config_from_type
from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T, is_transactional_verify
from flagmega.ir.types.dim_expr import is_bounded_rows
from flagmega.ir.types.distributed_inference import tensor_of


class AttentionPrimitiveSemanticTIRCandidateProvider:
    """Keep attention decomposition semantic until microkernel selection.

    The graph has already been schema-checked by each operation definition.
    This provider intentionally contributes no physical schedule parameters;
    targets may implement the same semantic operations with different kernel
    families without changing importer, rewrite, or pass behavior.
    """

    op_names = frozenset({'nn.rotary_embedding', 'nn.paged_attention', 'nn.update_paged_attention_kv_cache'})

    def propose(
        self,
        node: Node,
        context: TritonCandidateContext | None,
    ) -> TritonCandidateProposal | None:
        if (node.op not in self.op_names or node.attrs.get("cache_kind") == "index"
                or node.op == "nn.paged_attention" and len(node.inputs) != 3):
            return None
        if context is not None and (prefill := _propose_sm120_prefill(node, context)) is not None:
            return prefill
        if context is not None and node.op == "nn.rotary_embedding":
            source = context.module.node_map[node.inputs[1]].type
            if not isinstance(source, RefType):
                return propose_ragged(node, context, "rotary_positions", tensor_of(source).shape[0])
        if context is not None and node.op in {"nn.paged_attention", "nn.update_paged_attention_kv_cache"}:
            state = context.module.node_map[node.inputs[1]].type
            if is_ragged_paged_type(state):
                if node.op == "nn.paged_attention":
                    query = tensor_of(context.module.node_map[node.inputs[0]].type)
                    heads = query.shape[node.attrs["layout"].index("head")].fixed_value
                    return propose_ragged(node, context, "ragged_paged_attention", query.shape[0] * heads)
                return propose_ragged(node, context, "ragged_kv_update", dict(state.fields)["slot_mapping"].shape[0])
        if node.op == "nn.paged_attention":
            return None
        candidate = Candidate(f"semantic.{node.op}", {}, {})
        return TritonCandidateProposal(
            (candidate,), candidate.id, selection_kind="semantic_tir"
        )


_PREFILL_FAMILIES = {
    'nn.rotary_embedding': 'rotary_embedding',
    'nn.update_paged_attention_kv_cache': 'update_paged_attention_kv_cache',
}


def _propose_sm120_prefill(node, context):
    family = _PREFILL_FAMILIES.get(node.op)
    if (family is not None and effective_execution_mesh(context.module, node) == ExecutionMesh.dynamic()
            and (prefill := context.implementations(family, node=node, mode="prefill"))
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


def attention_prefill_work(node, module, *, corex=False):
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
    if corex and (config.cache_dtype != DType.BFLOAT16 or config.pooled_ratio is not None):
        return None
    if (config.pooled_ratio == 4 and is_transactional_verify(module.metadata)
            and family == "update_paged_attention_kv_cache"):
        if is_bounded_rows(tokens, max_rows=MAX_SMALL_T):
            return tokens, 1
        return 1, 1
    if family == "rotary_embedding":
        return tokens * (attrs["head_dim"] // (2 if attrs.get("compact") else 1)), 128
    return tokens, 1


__all__ = ["AttentionPrimitiveSemanticTIRCandidateProvider"]
