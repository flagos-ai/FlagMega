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
    if variant not in ("sm120_gqa_decode", "indexed_split_kv"):
        return
    query = tensor_of(module.node_map[node.inputs[0]].type)
    config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
    layout = node.attrs["layout"]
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
