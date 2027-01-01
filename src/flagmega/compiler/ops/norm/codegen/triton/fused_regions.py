# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused-region Triton candidate providers lowering to norm kernels."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.norm.codegen.triton.select import _rms_norm_row_partition
from flagmega.ir import Node


@register_fused_region_provider("rms_norm_silu", "rms_norm_cast", "l2_norm_scale_mul")
def propose_rms_norm_fused_region(node: Node, context, _hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal

    contract = vectorization_contract(node)
    row_tile, row_task_mapping = _rms_norm_row_partition(node, context)
    candidates = tuple(
        context.configure_implementation(
            impl,
            semantic_parameters={
                "vector_schedule": configured_vector_schedule(
                    contract, lowering="local_reduction", block_size=int(impl.parameters["block_size"]),
                ),
                **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
                **({"task_mapping": row_task_mapping} if row_task_mapping is not None else {}),
            },
            facts={"local_shard_reduction": True},
        )
        for impl in context.implementations("rms_norm", schedule="local", fuse_consumer=False)
    )
    return _default_proposal(context, node, "rms_norm", candidates) if candidates else None


@register_fused_region_provider("cooperative_rms_norm_cast")
def propose_cooperative_rms_norm_cast(node, context, _hint):
    if not context.cooperative_grid:
        return None
    for impl in context.implementations("rms_norm", node=node):
        if "cooperative_rms_norm_cast" in impl.contract.get("fusion_kinds", ()):
            candidate = context.configure_implementation(impl, facts={"local_shard_reduction": True})
            return TritonCandidateProposal((candidate,), candidate.id)
    return None


__all__ = ["propose_rms_norm_fused_region"]
