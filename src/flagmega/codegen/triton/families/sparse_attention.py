# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Top-k sparse attention over an explicit block-key tensor."""

from flagmega.codegen.triton.layout.operand_bindings import _buffer, _next_power_of_two, _pointer, _static_shape
from flagmega.codegen.triton.layout.physical_access import emit_active_extent, emit_local_scalar_offset
from flagmega.ir import RefType
from flagmega.ir.types.distributed_inference import tensor_of


class SparseIndexCandidateProvider:
    op_names = frozenset({"nn.sparse_index_select"})

    def propose(self, node, context):
        from flagmega.codegen.triton.candidates.core import propose_ragged

        key_type = context.module.node_map[node.inputs[1]].type
        if isinstance(key_type, RefType):
            return None
        query = tensor_of(context.module.node_map[node.inputs[0]].type)
        heads = query.shape[1].fixed_value if query.rank == 3 else 1
        return propose_ragged(node, context, "sparse_index_select", query.shape[0] * heads)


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
