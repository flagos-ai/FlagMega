# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Distribution candidates for embedding and packed QKV operations."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.ir import SBP, DistributedType, is_distributable
from flagmega.ir.formats.quantized import matrix_width
from flagmega.ir.schemas.states.paged_attention import is_ragged_paged_type
from flagmega.ir.types.distributed_inference import broadcast_ir_type, broadcast_type, tensor_of
from flagmega.passes.distributed.materialize.rotary_layouts import rotary_layouts
from flagmega.passes.distributed.providers.core import TypeInferenceCandidateProvider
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


__all__ = [
]


__all__ = ["QKVRoPEWithCacheCandidateProvider"]


class RoPECandidateProvider(TypeInferenceCandidateProvider):
    def __init__(self):
        super().__init__(frozenset({"nn.rope"}))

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
