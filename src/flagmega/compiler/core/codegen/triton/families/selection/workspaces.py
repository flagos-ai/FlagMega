# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""SM90 selected-kernel workspace ABI policy."""

from dataclasses import replace
from math import prod

from flagmega.ir import (
    Candidate,
    DistributedType,
    DType,
    IRModule,
    Node,
    TupleType,
    local_tensor_type,
    tensor_type,
)
from flagmega.ir.ops.nn.sampling.greedy_sample import GreedySample
from flagmega.ir.types.distributed_inference import tensor_of


def attach_workspace_requirements(
    node: Node,
    candidates: tuple[Candidate, ...],
    module: IRModule,
    *,
    mesh_hierarchy: tuple[int, ...],
    topology=None,
) -> tuple[Candidate, ...]:
    """Make internal scratch explicit before candidate selection is frozen."""

    result = []
    for candidate in candidates:
        requirements = _requirements(node, candidate, module, mesh_hierarchy, topology)
        result.append(
            replace(candidate, parameters={
                **dict(candidate.parameters),
                "workspaces": requirements,
            })
            if requirements else candidate
        )
    return tuple(result)


def _requirements(node, candidate, module, mesh_hierarchy, topology):
    family = str(candidate.parameters.get("family", ""))
    variant = str(candidate.parameters.get("variant", ""))
    mesh_size = prod(mesh_hierarchy)
    values = []

    def workspace(
        name, dtype, shape, alignment=256, *, lifetime="invocation"
    ):
        values.append({
            "name": name,
            "type": tensor_type(dtype, shape),
            "memory_space": "workspace",
            "alignment": alignment,
            "lifetime": lifetime,
        })

    _reserve_attention_workspaces(family, variant, module, node, topology, candidate, workspace)
    _reserve_quantized_workspaces(family, variant, module, node, candidate, workspace)
    if family == "gated_delta_net" and variant == "sm120_chunked_wy":
        tok_dim = tensor_of(node.type.fields[0]).shape[0]
        m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
        max_chunks = max(1, -(-m_max // 32))
        heads = int(node.attrs["num_value_heads"])
        key_heads = int(node.attrs["num_key_heads"])
        workspace("wy", DType.FLOAT16, (max_chunks, heads, 32, 68), 128)
        workspace("wy_qk", DType.FLOAT16, (max_chunks, key_heads, 32, 256), 128)
        workspace("wy_core", DType.FLOAT32, (tok_dim, heads * 128), 128)


    if family == "greedy_sample" and variant in ("distributed_argmax", "sm120_two_pass"):
        logits = module.node_map[GreedySample.logits.read(node.inputs)].type
        local = local_tensor_type(logits) if isinstance(logits, DistributedType) else logits
        owners = mesh_size
        if variant == "sm120_two_pass":
            tile = candidate.parameters["vocab_tile"]
            owners = (local.shape[1].fixed_value + tile - 1) // tile
        elif "ascend_greedy_cores" in candidate.parameters:
            from flagmega.compiler.core.codegen.triton.programs.kernel_programs import greedy_sample_strided_workers

            owners = greedy_sample_strided_workers(
                local.shape[1].fixed_value, candidate.parameters["vocab_tile"],
                candidate.parameters["ascend_greedy_cores"],
            )
        workspace("partial_max", DType.FLOAT32, (local.shape[0], owners), 128)
        workspace("partial_index", DType.INT32, (local.shape[0], owners), 128)

    if family == "gather_reduce_add_norm_stats":
        if not isinstance(node.type, TupleType) or len(node.type.fields) != 2:
            return ()
        value = tensor_of(node.type.fields[0])
        workspace("collective", value.dtype, value.shape)
        # One RMS partial per (mesh owner, owner-local PARTIAL-input row). The
        # partials kernel writes `shard_index * local_rows + row`, where local_rows
        # is the partial INPUT's local row count (token-replicated, so it spans
        # the token axis). The statistics OUTPUT may be token-sharded to a single
        # row per owner, so sizing by the output would undersize the workspace --
        # size by the input. M==1 (decode) keeps the flat (mesh_size,) layout.
        partial_type = module.node_map[node.inputs[0]].type
        local_partial = (
            local_tensor_type(partial_type)
            if isinstance(partial_type, DistributedType)
            else partial_type
        )
        from math import prod as _prod
        local_rows = _prod(dim.maximum for dim in local_partial.shape[:-1])
        partials_shape = (mesh_size,) if local_rows == 1 else (mesh_size, local_rows)
        workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)

    if family == "gather_reduce_add_norm_apply":
        components = 2 if bool(node.attrs.get("use_mean", False)) else 1
        collective_owner_count = int(
            candidate.parameters.get("owner_count", mesh_size)
        )
        # One (components, owner) statistics slab per owner-local outer (token)
        # row. The outer rows are the dimensions BEFORE the normalization axis;
        # the suffix shape[axis:] is reduced into a single statistic. M==1
        # (decode) keeps the flat single-row layout; M>1 (prefill) prepends the
        # row axis so each token reduces its own independent RMS. The renderer
        # iterates the FINER of the partial-input / value-output local domains
        # (by scalar capacity) and indexes the workspace by THAT domain's outer
        # rows; equal total capacity need not mean equal row count, so size from
        # the selected domain, not the output, or the store overruns the buffer.
        value_type = node.type.fields[0] if isinstance(node.type, TupleType) else node.type
        partial_type = module.node_map[node.inputs[0]].type
        local_value = (
            local_tensor_type(value_type)
            if isinstance(value_type, DistributedType)
            else value_type
        )
        local_partial = (
            local_tensor_type(partial_type)
            if isinstance(partial_type, DistributedType)
            else partial_type
        )
        partial_capacity = prod((dim.fixed_value for dim in local_partial.shape), start=1)
        value_capacity = prod((dim.fixed_value for dim in local_value.shape), start=1)
        domain_local = local_partial if partial_capacity <= value_capacity else local_value
        axis = int(node.attrs.get("axis", 0))
        axis = axis + len(domain_local.shape) if axis < 0 else axis
        local_rows = prod(
            (dim.fixed_value for dim in domain_local.shape[:axis]), start=1
        )
        partials_shape = (
            (components, collective_owner_count)
            if local_rows == 1
            else (local_rows, components, collective_owner_count)
        )
        workspace("norm_stats_partials", DType.FLOAT32, partials_shape, 128)

    return tuple(values)


def _reserve_attention_workspaces(family, variant, module, node, topology, candidate, workspace):
    if family == "paged_sparse_index_select" and variant == "sm120_parallel":
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        query = tensor_of(module.node_map[node.inputs[0]].type)
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
        pool = int(node.attrs["pool_size"])
        m_max = query.shape[0].fixed_value if query.shape[0].is_fixed else (query.shape[0].maximum or 1)
        workspace("sparse_rank_keys", DType.INT64, (m_max, config.max_sequence_length // pool), 128)
        return
    if family == "ragged_paged_attention" and variant == "sm120_gqa_decode":
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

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
        return
    if family == "paged_attention_split" and variant == "ordinary_split_kv":
        from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type

        query = tensor_of(module.node_map[node.inputs[0]].type)
        config = paged_attention_state_config_from_type(module.node_map[node.inputs[1]].type)
        layout = node.attrs["layout"]
        heads = query.shape[layout.index("head")].fixed_value
        # Keep CTA coverage near one chip wave and bound empty short-context
        # shards. The split points themselves use the actual context length.
        slots = max(1, min(8, (topology.sm_count + heads - 1) // heads,
                           config.max_sequence_length // candidate.parameters["token_tile"]))
        stats = (heads, slots)
        workspace("partial_max", DType.FLOAT32, stats)
        workspace("partial_sum", DType.FLOAT32, stats)
        workspace("partial_acc", DType.FLOAT32, (*stats, config.head_dim))


def _reserve_quantized_workspaces(family, variant, module, node, candidate, workspace):
    if family == "routed_nvfp4_mlp":
        _reserve_routed_nvfp4_workspaces(variant, module, node, candidate, workspace)
        return
    if family == "hc_norm_down":
        x_t = tensor_of(module.node_map[node.inputs[0]].type)
        tok_dim = x_t.shape[0]
        m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
        k = int(candidate.parameters["width"])
        n = int(candidate.parameters["out_width"])
        has_up = bool(candidate.parameters.get("has_up_collapse", False))
        if has_up:
            workspace("hc_inv_rms", DType.FLOAT32, (tok_dim, 4), 128)
            workspace("hc_down", DType.FLOAT32, (tok_dim, n), 128)
        if variant == "sm120_hc8_norm_dp4a_m8":
            groups = -(-m_max // 8)
            workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
            workspace("q8_scales", DType.FLOAT32, (groups * (k // 4),), 128)
        else:
            segs = k // 2048
            workspace("hc_x_i8", DType.UINT8, (tok_dim, k), 128)
            workspace("hc_x_sc", DType.FLOAT32, (tok_dim, segs), 128)
            workspace("hc_w_i8", DType.UINT8, (n, k), 128)
            workspace("hc_w_sc", DType.FLOAT32, (n, segs), 128)
            if has_up:
                workspace("hc_hi", DType.UINT8, (tok_dim, 256), 128)
                workspace("hc_hs", DType.FLOAT32, (tok_dim, 8), 128)
        return
    if family not in ("quantized_matmul", "q6_k_swiglu", "q6_k_split"):
        return
    if variant == "sm120_q6_k_dp4a":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        m_max = lhs.shape[0].fixed_value if lhs.shape[0].is_fixed else (lhs.shape[0].maximum or 1)
        k = lhs.shape[-1].fixed_value
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT16, (groups * (k // 4),), 128)
    elif variant == "sm120_q6_k_int8_mma":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        k = lhs.shape[-1].fixed_value
        if family == "q6_k_split":
            n = sum(tensor_of(f).shape[-1].fixed_value for f in node.type.fields)
        else:
            out = tensor_of(node.type)
            n = out.shape[-1].fixed_value * (2 if family == "q6_k_swiglu" else 1)
        workspace("dense_value", DType.UINT8, (lhs.shape[0], k * 2), 128)
        workspace("dense_weight", DType.UINT8, (n, k * 2), 128)
    elif variant == "sm120_q8_dp4a_m8":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        m_max = lhs.shape[0].fixed_value if lhs.shape[0].is_fixed else (lhs.shape[0].maximum or 1)
        k = lhs.shape[-1].fixed_value
        groups = -(-m_max // 8)
        workspace("q8_codes", DType.INT32, (groups * 2 * k,), 128)
        workspace("q8_scales", DType.FLOAT32, (groups * (k // 4),), 128)
    elif variant == "sm120_q8_int8_mma":
        lhs = tensor_of(module.node_map[node.inputs[0]].type)
        out = tensor_of(node.type)
        k = lhs.shape[-1].fixed_value
        n = out.shape[-1].fixed_value
        segs = k // 2048
        workspace("hc_x_i8", DType.UINT8, (lhs.shape[0], k), 128)
        workspace("hc_x_sc", DType.FLOAT32, (lhs.shape[0], segs), 128)
        workspace("hc_w_i8", DType.UINT8, (n, k), 128)
        workspace("hc_w_sc", DType.FLOAT32, (n, segs), 128)


def _reserve_routed_nvfp4_workspaces(variant, module, node, candidate, workspace):
    params = candidate.parameters
    x_t = tensor_of(module.node_map[node.inputs[0]].type)
    tok_dim = x_t.shape[0]
    m_max = tok_dim.fixed_value if tok_dim.is_fixed else (tok_dim.maximum or 1)
    k = int(params["hidden_size"])
    inter = int(params["intermediate_size"])
    experts = int(params["experts"])
    top_k = int(params["top_k"])
    workspace("moe_a_codes", DType.UINT8, (tok_dim, k // 2), 128)
    workspace("moe_a_scales", DType.UINT8, (tok_dim, k // 16), 128)
    workspace("moe_a_globals", DType.FLOAT32, (tok_dim,), 128)
    workspace("moe_act_bf16", DType.BFLOAT16, (tok_dim, top_k, inter), 128)
    workspace("moe_act_codes", DType.UINT8, (tok_dim, top_k, inter // 2), 128)
    workspace("moe_act_scales", DType.UINT8, (tok_dim, top_k, inter // 16), 128)
    workspace("moe_act_globals", DType.FLOAT32, (tok_dim, top_k), 128)
    if variant == "sm120_compact_m8":
        workspace("moe_parts", DType.BFLOAT16, (tok_dim, top_k, k), 128)
        workspace("moe_offsets", DType.INT32, (258,), 128)
        workspace("moe_sorted_tok", DType.INT32, (128,), 128)
        workspace("moe_sorted_route", DType.INT32, (128,), 128)
        workspace("moe_expert_bases", DType.INT64, (128,), 128)
        workspace("moe_unique_count", DType.INT32, (2,), 128)
    else:
        workspace("moe_parts", DType.INT32, (tok_dim, k), 128)
        max_blocks = max(3, -(-(m_max * top_k) // 512))
        workspace("moe_counts", DType.INT32, (experts, max_blocks), 128)
        workspace("moe_block_offs", DType.INT32, (experts, max_blocks), 128)
        workspace("moe_offsets", DType.INT32, (experts + 1,), 128)
        workspace("moe_expert_slots", DType.INT64, (experts,), 128)
        workspace("moe_sorted_tok", DType.INT32, (tok_dim, top_k), 128)
        workspace("moe_sorted_route", DType.INT32, (tok_dim, top_k), 128)
