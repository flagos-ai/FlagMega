# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused-region Triton candidate providers lowering to norm kernels."""

from __future__ import annotations

from collections.abc import Mapping
from math import prod

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.selection.fixed_tensor_tiles import (
    fixed_row_tile,
    uses_fixed_tensor_tiles,
)
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.norm.codegen.triton.select import _single_owner_multi_cta
from flagmega.ir import Node
from flagmega.ir.types.distributed_inference import tensor_of


@register_fused_region_provider("rms_norm_silu", "rms_norm_cast", "l2_norm_scale_mul")
def propose_rms_norm_fused_region(node: Node, context, _hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal

    contract = vectorization_contract(node)
    row_tile = None
    out_tensor = tensor_of(node.type)
    if out_tensor.rank >= 2 and all(dim.is_fixed for dim in out_tensor.shape[:-1]):
        outer_rows = prod(dim.fixed_value for dim in out_tensor.shape[:-1])
        if uses_fixed_tensor_tiles(node, context) or (
            outer_rows >= 8 and _single_owner_multi_cta(node, context)
        ):
            row_tile = fixed_row_tile(outer_rows, context)
    candidates = tuple(
        context.configure_implementation(
            impl,
            semantic_parameters={
                "vector_schedule": configured_vector_schedule(
                    contract, lowering="local_reduction", block_size=int(impl.parameters["block_size"]),
                ),
                **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
            },
            facts={"local_shard_reduction": True},
        )
        for impl in context.implementations("rms_norm", schedule="local", fuse_consumer=False)
    )
    return _default_proposal(context, node, "rms_norm", candidates) if candidates else None


__all__ = ["propose_rms_norm_fused_region"]
