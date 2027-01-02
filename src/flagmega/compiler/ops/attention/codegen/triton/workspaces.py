# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Workspace reservations for attention Triton kernels."""

from __future__ import annotations

from flagmega.compiler.core.codegen.triton.families.selection.workspaces import (
    register_workspace_calculator,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import _next_power_of_two
from flagmega.ir import DType
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import tensor_of


def uses_fp8_union_schedule(parameters):
    phases = tuple((name, warps) for name, _, warps in parameters.get("native_phase_launch_recipes", ()))
    return (
        parameters.get("sparse_decode_top_pages") == 32
        and len(phases) == 4
        and phases[0] == ("select_pages", 4)
        and phases[1] in (("split_k", 4), ("split_k", 8))
        and phases[2:] == (("sparse_split_k", 8), ("reduce", 4))
    )


def reserve_fp8_union_workspaces(workspace, tokens, heads):
    groups = (tokens + 7) // 8
    workspace("gqa_union_pages", DType.INT32, (groups, heads, 256), 128)
    # The schedule kernel addresses each pair of bytes as a uint16.
    workspace("gqa_union_tok_mask", DType.UINT8, (groups, heads, 256, 2), 128)
    workspace("gqa_union_ranks", DType.UINT8, (groups, heads, 256, 2), 128)
    workspace("gqa_union_count", DType.INT32, (groups, heads), 128)


@register_workspace_calculator("paged_sparse_index_select")
def _reserve_paged_sparse_index_workspaces(*, variant, module, node, candidate, workspace, **_):
    if variant not in ("sm120_parallel", "ranked", "c220_phased"):
        return
    query = tensor_of(module.node_map[node.inputs[0]].type)
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    pool = int(node.attrs["pool_size"])
    m_max = query.shape[0].fixed_value if query.shape[0].is_fixed else (query.shape[0].maximum or 1)
    groups = config.max_sequence_length // pool
    if variant == "ranked":
        groups = _next_power_of_two(groups)
    elif variant == "c220_phased":
        tile = int(candidate.parameters["tile_p"])
        groups = max(tile, -(-groups // tile) * tile)
    workspace("sparse_rank_keys", DType.INT64, (m_max, groups), 128)


@register_workspace_calculator("ragged_paged_attention")
def _reserve_ragged_paged_attention_workspaces(*, variant, module, node, candidate, workspace, **_):
    if variant not in (
        "sm120_gqa_decode", "sm120_gqa_decode_packed", "sm120_gqa_decode_fp8", "sm120_gqa_decode_fp8_sparse",
        "indexed_split_kv", "c220_indexed_split_kv",
    ):
        return
    query = tensor_of(module.node_map[node.inputs[0]].type)
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    layout = (node.attrs.get("schedule_hint") or node.attrs)["layout"]
    tok_dim = query.shape[layout.index("seq")]
    m_max = int(candidate.parameters.get(
        "max_tokens",
        tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1),
    ))
    q_heads = query.shape[layout.index("head")].fixed_value
    splits = int(candidate.parameters.get("num_splits", 16))
    workspace("gqa_partial_m", DType.FLOAT32, (m_max, q_heads, splits), 128)
    workspace("gqa_partial_l", DType.FLOAT32, (m_max, q_heads, splits), 128)
    workspace("gqa_partial_acc", DType.FLOAT32, (m_max, q_heads, splits, config.head_dim), 128)
    sparse_top = int(candidate.parameters.get("sparse_decode_top_pages", 0))
    if variant == "sm120_gqa_decode_fp8_sparse" and sparse_top:
        heads = config.num_kv_heads
        workspace("gqa_selected_pages", DType.INT32, (m_max, heads, sparse_top), 128)
        if uses_fp8_union_schedule(candidate.parameters):
            reserve_fp8_union_workspaces(workspace, m_max, heads)


@register_workspace_calculator("paged_attention_split")
def _reserve_paged_attention_split_workspaces(*, variant, module, node, topology, candidate, workspace, **_):
    if variant != "ordinary_split_kv":
        return
    query = tensor_of(module.node_map[node.inputs[0]].type)
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    layout = node.attrs["layout"]
    heads = query.shape[layout.index("head")].fixed_value
    slots = max(1, min(8, (topology.sm_count + heads - 1) // heads,
                       config.max_sequence_length // candidate.parameters["token_tile"]))
    stats = (heads, slots)
    workspace("partial_max", DType.FLOAT32, stats)
    workspace("partial_sum", DType.FLOAT32, stats)
    workspace("partial_acc", DType.FLOAT32, (*stats, config.head_dim))

@register_workspace_calculator("sdpa")
def _reserve_sdpa_prefix_workspaces(*, module, node, candidate, workspace, **_):
    if candidate.parameters.get("sdpa_dispatch") != "prefix_split":
        return
    query = tensor_of(module.node_map[node.inputs[0]].type)
    stats = (int(candidate.parameters["prefix_splits"]), *(dim.fixed_value for dim in query.shape[:2]))
    workspace("prefix_partial_m", DType.FLOAT32, stats, 128)
    workspace("prefix_partial_l", DType.FLOAT32, stats, 128)
    workspace("prefix_partial_acc", DType.FLOAT32, (*stats, query.shape[2].fixed_value), 128)
