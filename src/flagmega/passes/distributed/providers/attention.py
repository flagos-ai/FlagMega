# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for embedding and packed QKV operations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import product
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import SBP, DistributedType, IRType, Node, get_definition, is_distributable
from flagmega.ir.formats.quantized import matrix_width
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_type, tensor_of
from flagmega.passes.distributed.materialize.rotary_layouts import rotary_layouts
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider, memory_cost_factors
from flagmega.passes.distributed.providers.core import _candidate_id as _candidate_id
from flagmega.passes.distributed.providers.core import _cost_candidate as _cost_candidate
from flagmega.passes.distributed.providers.core import _matmul_work as _matmul_work
from flagmega.passes.distributed.providers.core import _mesh_axis_combinations as _mesh_axis_combinations
from flagmega.passes.distributed.providers.core import _replicated as _replicated
from flagmega.passes.distributed.providers.core import _shard_count as _shard_count
from flagmega.passes.distributed.providers.core import _tensor_bytes as _tensor_bytes
from flagmega.passes.distributed.providers.qkv_cache import (
    QKVRoPEWithCacheCandidateProvider as QKVRoPEWithCacheCandidateProvider,
)
from flagmega.passes.distributed.providers.qkv_layouts import _PACKED_QKV_OBJECTIVE as _PACKED_QKV_OBJECTIVE
from flagmega.passes.distributed.providers.qkv_layouts import (
    PackedQKVParallelLinearCombineCandidateProvider as PackedQKVParallelLinearCombineCandidateProvider,
)
from flagmega.passes.distributed.providers.qkv_layouts import (
    _have_coupled_qkv_output_policies as _have_coupled_qkv_output_policies,
)
from flagmega.passes.distributed.providers.qkv_layouts import _packed_qkv_combine_cost as _packed_qkv_combine_cost
from flagmega.passes.distributed.providers.qkv_layouts import (
    _packed_qkv_local_shape_cost as _packed_qkv_local_shape_cost,
)
from flagmega.passes.distributed.providers.qkv_layouts import (
    _packed_qkv_materialized_type as _packed_qkv_materialized_type,
)
from flagmega.passes.distributed.providers.qkv_layouts import _qkv_tail_types as _qkv_tail_types
from flagmega.passes.distributed.providers.qkv_layouts import _same_tuple_tensors as _same_tuple_tensors
from flagmega.passes.distributed.providers.qkv_layouts import _target_qkv_cost as _target_qkv_cost
from flagmega.passes.distributed.providers.qkv_parallel import (
    PackedQKVParallelLinearCandidateProvider as PackedQKVParallelLinearCandidateProvider,
)
from flagmega.passes.distributed.search.candidate_identity import distributed_candidate_id
from flagmega.passes.distributed.search.candidates import (
    DistributedCandidate,
    DistributedCandidateContext,
    DistributedCandidateProviderBase,
)


class EmbeddingCandidateProvider(DistributedCandidateProviderBase):
    """Project a decode embedding's feature layout through the table lookup.

    This is the rank-general equivalent of nncase's ``GatherCandidateProvider``
    for ``gather(weight, indices, axis=0)``.  The vocabulary axis must remain
    broadcast because every owner may observe any token id.  Output axes that
    originate in ``indices`` also remain broadcast; the trailing embedding
    feature axis may be split and is projected exactly to weight axis 1.
    """

    op_names = frozenset({"nn.embedding"})
    allows_partial_inputs = False
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        if len(node.inputs) != 2:
            return ()
        module = context.module
        indices = tensor_of(module.node_map[node.inputs[0]].type)
        weight = tensor_of(module.node_map[node.inputs[1]].type)
        output = tensor_of(node.type)
        if (
            weight.rank != 2
            or output.rank != indices.rank + 1
            or output.shape[:-1] != indices.shape
            or output.shape[-1] * prod(node.attrs.get("output_lanes", ()))
            != matrix_width(weight, node.attrs.get("weight_encoding"))
        ):
            return ()

        replicated = _replicated(context, 0)
        values = [replace(replicated, reason="embedding-replicated")]
        if node.attrs.get("weight_encoding") is not None:
            # Packed rows have a different byte extent from decoded features.
            # Keep the immutable table canonical; consumers may shard activations.
            return tuple(_cost_candidate(context, candidate) for candidate in values)
        placement = context.placement
        for hierarchy_axes in _mesh_axis_combinations(placement):
            for output_index, feature_policy in enumerate(
                    context.split_candidates(
                        output,
                        output.rank - 1,
                        hierarchy_axes,
                        purpose="output",
                    )):
                weight_policies = [SBP.broadcast(), feature_policy]
                output_policies = [SBP.broadcast() for _ in range(output.rank - 1)]
                output_policies.append(feature_policy)
                weight_type = DistributedType(
                    weight,
                    tuple(weight_policies),
                    placement,
                )
                output_type = DistributedType(
                    output,
                    tuple(output_policies),
                    placement,
                )
                if not is_distributable(weight, tuple(weight_policies), placement):
                    continue
                values.append(
                    DistributedCandidate(
                        _candidate_id(
                            node.id,
                            f"variant_{output_index}.feature_split",
                            hierarchy_axes,
                            placement,
                        ),
                        output_type,
                        (
                            broadcast_type(indices, placement),
                            weight_type,
                        ),
                        0,
                        "embedding-exact-output-sbp",
                        objective_kind="analytic",
                        objective_model="flagmega.embedding-gather-bytes/v1",
                        objective_evidence=(
                            "nncase-gather-output-layout-projection",
                            "feature-local-bytes",
                            "vocabulary-axis-broadcast",
                        ),
                    ))
        return tuple(_cost_candidate(context, candidate) for candidate in values)


class RaggedPagedAttentionCandidateProvider(TypeInferenceCandidateProvider):
    """Admit compact ragged batches directly to AutoDistributed."""

    def __init__(self) -> None:
        super().__init__(frozenset({"nn.paged_attention"}))

    def _enumerate_candidates(self, context: DistributedCandidateContext) -> tuple[DistributedCandidate, ...]:
        state = context.module.node_map[context.source_call.inputs[1]].type
        if not is_ragged_paged_type(state):
            return ()
        return super()._enumerate_candidates(context)


class PagedAttentionPartialCandidateProvider(TypeInferenceCandidateProvider):
    """Infer partial-state candidates from available query layouts."""

    def __init__(self) -> None:
        super().__init__(frozenset({"ftt.paged_attention_partial"}))


class PagedAttentionCombineCandidateProvider(DistributedCandidateProviderBase):
    """Enumerate legal materialization/reduce-scatter output contracts."""

    op_names = frozenset({"ftt.paged_attention_combine", "ftt.paged_attention_gated_combine"})
    allows_partial_inputs = True
    is_exhaustive = True

    def _enumerate_candidates(
        self,
        context: DistributedCandidateContext,
    ) -> tuple[DistributedCandidate, ...]:
        node = context.source_call
        gated = node.op == 'ftt.paged_attention_gated_combine'
        if len(context.available_input_types) != (4 if gated else 3):
            return ()
        expected = node.attrs.get("output_type")
        if not isinstance(expected, IRType):
            return ()
        expected_tensor = tensor_of(expected)
        definition = get_definition(node.op)
        outputs = () if gated else context.leaf_candidate_types(expected_tensor)
        candidates: list[DistributedCandidate] = []
        seen: set[tuple[IRType, tuple[IRType, ...]]] = set()
        for input_types in product(*context.available_input_types):
            typed_inputs = tuple(
                Node(
                    f"<{node.id}.input.{index}>",
                    "builtin.var",
                    (),
                    value_type,
                    attrs={"name": f"<{node.id}.input.{index}>"},
                )
                for index, value_type in enumerate(input_types)
            )
            # A materialized gate already fixes the output ownership. Do not
            # discard valid producer layouts absent from the leaf generator.
            for output_type in ((input_types[3],) if gated else outputs):
                normalized = definition.normalize_attrs({
                    **dict(node.attrs),
                    "output_type": output_type,
                })
                try:
                    inferred = definition.infer_type(typed_inputs, normalized)
                except (IRSchemaError, AssertionError, ValueError):
                    continue
                if inferred != output_type:
                    continue
                relation = (output_type, tuple(input_types))
                if relation in seen:
                    continue
                seen.add(relation)
                attrs = definition.ir_attrs(normalized)
                model = context.operation_cost_model
                factors = model.cost_factors(definition, typed_inputs, attrs, output_type)
                candidates.append(DistributedCandidate(
                    distributed_candidate_id(
                        node.id,
                        "paged_attention_combine",
                        output_type,
                        tuple(input_types),
                    ),
                    output_type,
                    tuple(input_types),
                    model.get_latency(
                        factors if factors is not None else memory_cost_factors(
                            output_type, input_types, dim_bindings=model.dim_bindings),
                        output_type),
                    "paged-attention-combine-sbp",
                    target_op=node.op,
                    objective_kind="analytic" if factors is not None else "heuristic",
                    objective_model=model.identity,
                    objective_evidence=(
                        "matching-p-max-p-sum-p-sum-states",
                        "output-type-rebuild",
                    ),
                    target_attrs=attrs,
                ))
        return tuple(candidates)

    def create_candidate_attrs(
        self,
        context: DistributedCandidateContext,
        return_type: IRType,
    ) -> Mapping[str, object]:
        definition = get_definition(context.source_call.op)
        return definition.ir_attrs(definition.normalize_attrs({
            **dict(context.source_call.attrs),
            "output_type": return_type,
        }))


__all__ = [
    "PagedAttentionCombineCandidateProvider",
    "PagedAttentionPartialCandidateProvider",
]


__all__ = ["QKVRoPEWithCacheCandidateProvider"]


class RoPECandidateProvider(TypeInferenceCandidateProvider):
    def __init__(self):
        super().__init__(frozenset({"nn.rope", "ftt.vectorized_rope"}))

    def _enumerate_candidates(self, context):
        results = {candidate.id: candidate for candidate in super()._enumerate_candidates(context)}
        node = context.source_call
        tensors = tuple(tensor_of(context.module.node_map[value].type) for value in node.inputs)
        tables = tuple(broadcast_ir_type(tensor, context.placement) for tensor in tensors[1:])
        for layout in dict.fromkeys(rotary_layouts(context, tensors[0], 1, 2, node.attrs.get("rotary_dim"))):
            candidate = self._candidate(context, (layout, *tables))
            if candidate is not None:
                results[candidate.id] = candidate
        return tuple(results.values())
