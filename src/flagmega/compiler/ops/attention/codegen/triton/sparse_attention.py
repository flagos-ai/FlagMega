# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Top-k selection over explicit block keys and paged key histories."""

from flagmega.compiler.core.codegen.triton.families.bindings.common import register_builtin_family_encoder
from flagmega.compiler.core.codegen.triton.families.selection.core import register_triton_candidate_provider
from flagmega.compiler.core.codegen.triton.families.selection.dispatch import (
    is_portable_variant,
    select_scheduled_implementation,
)
from flagmega.compiler.core.codegen.triton.layout.operand_bindings import (
    _buffer,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _static_shape,
    _triton_dtype,
)
from flagmega.compiler.core.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.contracts.schedule_solver import ScheduleProblem
from flagmega.ir import RefType, type_from_data
from flagmega.ir.schemas.states.paged_attention import paged_attention_state_config_from_type
from flagmega.ir.types.distributed_inference import tensor_of


@register_triton_candidate_provider
class SparseIndexCandidateProvider:
    op_names = frozenset({"nn.sparse_index_select"})

    def propose(self, node, context):
        from flagmega.compiler.core.codegen.triton.families.selection.core import _proposal, propose_ragged

        key_type = context.module.node_map[node.inputs[1]].type
        query = tensor_of(context.module.node_map[node.inputs[0]].type)
        if isinstance(key_type, RefType):
            if key_type.name != "paged_attention_kv_cache":
                return None
            config = paged_attention_state_config_from_type(key_type)
            if config.is_ragged or config.kv_quant or config.num_kv_heads != 1:
                return None
            rotary = node.attrs["rotary_dim"]
            if (type(rotary) is not int or rotary <= 0 or rotary % 2 or rotary > config.head_dim
                    or not node.attrs["tail"] or node.attrs["topk"] % node.attrs["pool_size"]
                    or config.pooled_ratio not in (None, node.attrs["pool_size"])):
                return None
            from flagmega.ir.schemas.states.speculative_verify import is_transactional_verify

            params = {"transactional_verify": True} if is_transactional_verify(context.module.metadata) else {}
            hardware = getattr(context.target, "hardware", None)
            m_dim = query.shape[0]
            m_max = m_dim.fixed_value if m_dim.is_fixed else (m_dim.maximum or 1)
            if hardware is not None and context.codegen_backend in (None, "triton"):
                candidates = context.implementations("paged_sparse_index_select", node=node)
                problem = ScheduleProblem(
                    "attention", m=m_max, n=int(node.attrs["topk"]), k=config.head_dim,
                    dtype=query.dtype, fusion_role="paged_sparse_index",
                )
                impl, rule = select_scheduled_implementation(hardware, candidates, problem, allow_portable=False)
                if impl is not None and rule is not None and not is_portable_variant(impl.variant):
                    sched_params = {
                        **params,
                        "tile_p": int(rule.candidate.tile_n),
                        "compute_num_warps": int(rule.candidate.num_warps),
                        "score_ctas": max(1, int(hardware.compute.count)),
                    }
                    return _proposal((context.configure_implementation(impl, semantic_parameters=sched_params),))
            portable = tuple(
                impl for impl in context.implementations("paged_sparse_index_select", node=node)
                if is_portable_variant(impl.variant)
            )
            return propose_ragged(
                node, context, "paged_sparse_index_select", query.shape[0],
                implementations=portable or None, semantic_parameters=params or None,
            )
        heads = query.shape[1].fixed_value if query.rank == 3 else 1
        return propose_ragged(node, context, "sparse_index_select", query.shape[0] * heads)


@register_builtin_family_encoder('sparse_index_select')
def sparse_index_select_call(raw):
    query = _buffer(raw, "inputs", "query")
    keys = _buffer(raw, "inputs", "block_keys")
    result = _buffer(raw, "outputs", "result")
    query_shape = _static_shape(query["abi"], "local_capacity_shape")
    key_shape = _static_shape(keys["abi"], "local_capacity_shape")
    topk = raw["semantic_attrs"]["topk"]

    def access(buffer, coordinates):
        return f"{_pointer(buffer)} + ({emit_local_scalar_offset(buffer['abi'], coordinates)})"

    query_prefix = ("_fm_token", "_fm_head") if len(query_shape) == 3 else ("_fm_token",)
    key_prefix = ("_fm_sequence",) if len(key_shape) == 3 else ()
    offsets = _buffer(raw, "inputs", "auxiliaries") if key_prefix else None
    return {
        "topk": topk,
        "heads": query_shape[1] if len(query_shape) == 3 else 1,
        "blocks": emit_active_extent(keys["abi"], len(key_shape) - 2),
        "width": query_shape[-1],
        "tile_d": _next_power_of_two(query_shape[-1]),
        "tile_b": 16,
        "query": access(query, (*query_prefix, "_fm_dim")),
        "key_ptr": access(keys, (*key_prefix, "_fm_block[:, None]", "_fm_dim[None, :]")),
        "result": access(result, (*query_prefix, "_fm_rank")),
        "offsets": access(offsets, ("_fm_mid",)) if offsets is not None else None,
        "sequences": emit_active_extent(keys["abi"], 0) if offsets is not None else None,
    }


@register_builtin_family_encoder('paged_sparse_index_select', category='attention')
def paged_sparse_index_select_call(raw):
    state = type_from_data(next(item["type"] for item in raw["inputs"] if item["formal"] == "block_keys"))
    config = paged_attention_state_config_from_type(state)
    cache = _buffer(raw, "inputs", "block_keys")
    pages = _buffer(raw, "inputs", "block_keys", 4)
    slots = _buffer(raw, "inputs", "block_keys", 3)
    query = _buffer(raw, "inputs", "query")
    layer = _buffer(raw, "inputs", "auxiliaries")
    norm = _buffer(raw, "inputs", "auxiliaries_1")
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]
    ratio = attrs["pool_size"]
    k_groups = attrs["topk"] // ratio
    tile_p = int(raw.get("parameters", {}).get("tile_p", 16))
    k_pad = max(tile_p, _next_power_of_two(k_groups))
    m_cap, heads, width = _static_shape(query["abi"], "local_capacity_shape")
    call = {
        "cache": _pointer(cache), "pages": _pointer(pages), "slots": _pointer(slots),
        "query": _pointer(query), "norm": _pointer(norm), "result": _pointer(result),
        "layer": _scalar_expression(layer), "heads": heads, "heads_pad": _next_power_of_two(heads), "width": width,
        "tile_d": _next_power_of_two(width), "tile_p": tile_p, "k_groups": k_groups, "k_pad": k_pad,
        "tile_out": _next_power_of_two(attrs["topk"] + ratio - 1),
        "tokens": emit_active_extent(query["abi"], 0), "cache_strides": cache["abi"]["scalar_storage_strides"],
        "query_strides": query["abi"]["scalar_storage_strides"], "block": config.block_size,
        "pool": ratio, "pooled": config.pooled_ratio is not None, "budget": attrs["topk"],
        "query_block": 1 if raw.get("parameters", {}).get("transactional_verify") else attrs["query_block"],
        "rotary": attrs["rotary_dim"], "theta": attrs["theta"],
        "epsilon": attrs["epsilon"], "dtype": _triton_dtype(cache["abi"]["scalar_dtype"]),
    }
    if raw.get("variant") == "sm120_parallel":
        warps = int(raw.get("parameters", {}).get("compute_num_warps", 4))
        score_ctas = int(raw.get("parameters", {}).get("score_ctas", 36))
        max_groups = config.max_sequence_length // ratio
        call.update(
            max_groups=max_groups,
            rank_keys_ptr=_pointer(_buffer(raw, "workspaces", "sparse_rank_keys")),
            native_phases=(
                ("score", (score_ctas, m_cap, 1), warps, None),
                ("topk", (m_cap, 1, 1), 4, None),
            ),
        )
    return call
