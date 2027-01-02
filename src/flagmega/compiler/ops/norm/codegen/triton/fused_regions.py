# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused-region Triton candidate providers lowering to norm kernels."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from flagmega.abi.package.vectorization import configured_vector_schedule, vectorization_contract
from flagmega.compiler.core.codegen.triton.families.selection.core import TritonCandidateProposal
from flagmega.compiler.core.codegen.triton.layout.distributed import _canonical_writer_active
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _next_power_of_two, _pointer
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.compiler.ops.fused.codegen.triton.select import register_fused_region_provider
from flagmega.compiler.ops.norm.codegen.triton.select import _rms_norm_row_partition
from flagmega.ir import Node, logical_type


@register_fused_region_provider("rms_norm_silu", "rms_norm_cast", "l2_norm_scale_mul", "rms_norm_concat")
def propose_rms_norm_fused_region(node: Node, context, hint: Mapping[str, object]):
    from flagmega.compiler.core.codegen.triton.families.selection.core import _default_proposal

    kind = hint["fusion_kind"]
    implementations = tuple(
        impl for impl in context.implementations("rms_norm", schedule="local", fuse_consumer=False)
        if kind in impl.contract.get("fusion_kinds", ())
    )
    if not implementations:
        return None
    if kind == "rms_norm_concat":
        from flagmega.compiler.core.codegen.triton.families.selection.core import propose_ragged

        result_type = node.type.fields[0]
        tokens = logical_type(result_type).shape[0]
        row_tile, _ = _rms_norm_row_partition(replace(node, type=result_type), context)
        num_taps = int(hint["num_taps"])
        return propose_ragged(
            node, context, "rms_norm", tokens * (1 + num_taps), implementations=implementations,
            semantic_parameters={
                "tap_operand_indices": hint["tap_operand_indices"], "num_taps": num_taps,
                **({"fixed_row_tile": row_tile} if row_tile is not None else {}),
            },
        )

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
        for impl in implementations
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


def encode_rms_norm_tap_pack(raw, encode_norm):
    norm, concat = (item["buffers"][0] for item in raw["outputs"])
    call = encode_norm(raw, norm)
    width = call["normalization_size"]
    offsets = ("rms_outer_index", "rms_reduction_offsets")
    taps = []
    for slot, index in enumerate(raw["parameters"]["tap_operand_indices"]):
        tap = raw["inputs"][index]["buffers"][0]
        concat_offsets = (offsets[0], f"({slot * width} + {offsets[1]})")
        taps.append({
            "pointer": _pointer(tap),
            "offset": emit_local_scalar_offset(tap["abi"], offsets),
            "concat_offset": emit_local_scalar_offset(concat["abi"], concat_offsets),
        })
    return {
        **call,
        "taps": taps,
        "tap_tile": _next_power_of_two(width),
        "concat_result": _pointer(concat),
        "concat_writer_active": _canonical_writer_active(concat["abi"]),
    }


__all__ = ["encode_rms_norm_tap_pack", "propose_rms_norm_fused_region"]
