# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.dsa_indexer import DsaIndexerState
from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_bool, _scalar_int
from flagmega.errors import EvaluationError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.nn.attention.attention_layout import from_seq_head_dim, to_seq_head_dim
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention, _online_attention
from flagmega.ir.ops.nn.attention.head_window import head_window_view
from flagmega.ir.ops.nn.norm.norm_common import repack_default_vector, unpack_default_vector
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_dsa_paged_attention_gated(cls, node, arguments, context):
    attention = DsaPagedAttention.infer_type(
        tuple(context.module.node_map[value] for value in node.inputs[:4]), node.attrs)
    attended = DsaPagedAttention.evaluate(node, arguments[:4], context)
    gate = unpack_default_vector(arguments[4], tensor_of(context.module.node_map[node.inputs[4]].type))
    gate = head_window_view(gate, node.attrs.get("gate_window"))
    output = unpack_default_vector(attended, tensor_of(attention)).float() * gate.float().sigmoid()
    return repack_default_vector(output, tensor_of(node.type))


def evaluate_dsa_indexer(cls, node, arguments, context):
    import torch
    q_flat = cls.q.read(arguments)
    key = cls.key.read(arguments)
    gate = cls.gate.read(arguments)
    weights = cls.weights.read(arguments)
    state = cls.state.read(arguments)
    if not isinstance(state, DsaIndexerState):
        raise EvaluationError("DSA indexer state must evaluate to DsaIndexerState.")
    if node.attrs.get("state_layer_ids") and tuple(node.attrs["state_layer_ids"]) != state.config.layer_ids:
        raise EvaluationError("DSA state_layer_ids disagree with the runtime state contract.")
    layer = _scalar_int(cls.layer_id.read(arguments))
    advance = _scalar_bool(cls.advance_sequence.read(arguments))
    d = int(node.attrs["index_head_dim"])
    heads = int(node.attrs["index_n_heads"])
    pool = int(node.attrs["index_kpool"])
    topk = int(node.attrs["index_topk"])
    eps = float(node.attrs["epsilon"])
    tokens = q_flat.shape[0]
    q = q_flat.float().reshape(tokens, heads, d)
    k = key.float()
    norm_weight = cls.k_norm_weight.read(arguments).float()
    norm_bias = cls.k_norm_bias.read(arguments).float()
    k = (k - k.mean(-1, keepdim=True)) / torch.sqrt(k.var(-1, unbiased=False, keepdim=True) + eps)
    k = (k * norm_weight + norm_bias).to(key.dtype)
    gate = gate.to(key.dtype)
    valid = torch.ones((tokens, 1), dtype=key.dtype, device=key.device)
    packed = torch.cat((k, gate, valid), dim=-1)
    base = state.sequence_length
    state.append(packed, layer_id=layer, advance_sequence=advance)
    length = base + tokens
    packed_states = state.history(layer_id=layer, length=length)
    keys = packed_states[:, :d]
    gate_scores = packed_states[:, d:2 * d]
    valid_keys = packed_states[:, -1].bool()
    first = int(torch.nonzero(valid_keys, as_tuple=False)[0].item()) if bool(valid_keys.any()) else length
    pool_count = (length - first + pool - 1) // pool if first < length else 0
    if pool_count:
        offsets = torch.arange(pool_count * pool, device=key.device).reshape(pool_count, pool)
        pool_indices = first + offsets
        safe = pool_indices.clamp(0, max(length - 1, 0))
        grouped_keys = keys[safe]
        grouped_gate = gate_scores[safe]
        grouped_valid = valid_keys[safe] & (pool_indices < length)
        pool_valid = grouped_valid.all(-1)
        logits = grouped_gate.float() + cls.compress_ape.read(arguments).float()[None, :, :]
        logits = logits.masked_fill(~grouped_valid[:, :, None], float("-inf"))
        probabilities = torch.nan_to_num(torch.softmax(logits, dim=1)).to(keys.dtype)
        pool_keys = (probabilities * grouped_keys).sum(dim=1)
        scores = torch.einsum("thd,pd->thp", q.float(), pool_keys.float())
        scores = torch.relu(scores * (d ** -0.5))
        index_scores = (weights.float()[:, :, None] * scores).sum(dim=1)
    else:
        pool_indices = torch.empty((0, pool), dtype=torch.int64, device=key.device)
        pool_valid = torch.empty((0,), dtype=torch.bool, device=key.device)
        index_scores = torch.empty((tokens, 0), dtype=torch.float32, device=key.device)
    visible = torch.zeros((tokens, length), dtype=torch.bool, device=key.device)
    positions = base + torch.arange(tokens, device=key.device)
    visible = (torch.arange(length, device=key.device)[None, :] <= positions[:, None]) & valid_keys[None, :]
    pool_end = pool_indices[:, -1].clamp(0, max(length - 1, 0)) if pool_count else pool_indices.new_empty((0,))
    candidates = (visible[:, pool_end] if pool_count else visible.new_empty((tokens, 0)))
    candidates &= pool_valid[None, :] if pool_count else candidates
    select = min(topk // pool, index_scores.shape[-1])
    if select:
        masked = index_scores.masked_fill(~candidates, torch.finfo(index_scores.dtype).min)
        selected = torch.topk(masked, select, dim=-1).indices
        selected_valid = candidates.gather(-1, selected)
        selected_indices = pool_indices[selected]
        selected_indices = selected_indices.masked_fill(~selected_valid[..., None], -1).reshape(tokens, -1)
    else:
        selected_indices = torch.empty((tokens, 0), dtype=torch.int64, device=key.device)
    width = topk + (pool - 1 if node.attrs["always_select_tail"] else 0)
    result = torch.full((tokens, width), -1, dtype=torch.int32, device=key.device)
    result[:, :min(selected_indices.shape[1], width)] = selected_indices[:, :width].to(torch.int32)
    if node.attrs["always_select_tail"] and pool > 1:
        visible_count = visible.sum(-1)
        tail_count = visible_count.remainder(pool)
        tail_start = first + visible_count - tail_count
        offsets = torch.arange(pool - 1, device=key.device)
        tail = tail_start[:, None] + offsets[None, :]
        tail_valid = (offsets[None, :] < tail_count[:, None]) & (tail < length)
        tail = tail.masked_fill(~tail_valid, -1).to(torch.int32)
        begin = topk
        result[:, begin:begin + pool - 1] = tail
    return result


def evaluate_dsa_paged_attention(cls, node, arguments, context):
    from flagmega.ir.schemas.paged_attention_layout import pack_dim_from_scalar, unpack_dim_to_scalar
    input_type = tensor_of(context.types[cls.q.read(node.inputs)])
    query_type = input_type
    if not isinstance(input_type.dtype, VectorType):
        dim_axis = tuple(node.attrs["layout"]).index("dim")
        dim = input_type.shape[dim_axis].fixed_value
        lanes = int(node.attrs["lanes"])
        if dim % lanes:
            raise EvaluationError("DSA scalar query dimension is not divisible by the configured lanes.")
        shape = list(input_type.shape)
        shape[dim_axis] = dim // lanes
        query_type = tensor_type(VectorType(input_type.dtype, (lanes,)), shape,
                                 layout=input_type.layout)
    q = unpack_dim_to_scalar(cls.q.read(arguments), input_type, tuple(node.attrs["layout"]).index("dim"))
    q = to_seq_head_dim(q, tuple(node.attrs["layout"]))
    topk = cls.topk.read(arguments)
    state = cls.state.read(arguments)
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("DSA paged-attention state must evaluate to PagedAttentionState.")
    state.validate()
    layer = _scalar_int(cls.layer_id.read(arguments))
    base = int(state.slot_mapping[0].item())
    keys, values = state.gather(layer_id=layer, length=base + q.shape[0])
    if q.shape[1] % keys.shape[1]:
        raise EvaluationError("DSA query heads must be divisible by KV heads.")
    group = q.shape[1] // keys.shape[1]
    if group != 1:
        keys = keys.repeat_interleave(group, dim=1)
        values = values.repeat_interleave(group, dim=1)
    results = []
    for row, query in enumerate(q):
        length = base + row + 1
        indices = topk[row].to(dtype=context.torch.int64)
        valid = (indices >= 0) & (indices < length)
        indices = indices[valid]
        if indices.numel() == 0:
            raise EvaluationError("DSA top-k selection produced no visible key.")
        if node.attrs.get("probability_rounding", "normalized") == "online_bf16":
            traversed = indices if node.attrs.get("index_traversal", "slots") == "compact" else topk[row]
            results.append(_online_attention(context.torch, query, traversed, keys, values,
                                             length, float(node.attrs["scale"])))
            continue
        selected_keys = keys[indices]
        selected_values = values[indices]
        scores = context.torch.einsum("hd,shd->hs", query.float(), selected_keys.float()) * float(node.attrs["scale"])
        probabilities = context.torch.softmax(scores, dim=-1, dtype=context.torch.float32).to(dtype=query.dtype)
        results.append(context.torch.einsum("hs,shd->hd", probabilities, selected_values.to(probabilities.dtype)))
    result = context.torch.stack(results)
    result = from_seq_head_dim(result, tuple(node.attrs["layout"]))
    if isinstance(query_type.dtype, VectorType):
        result = pack_dim_from_scalar(result, query_type.dtype, tuple(node.attrs["layout"]).index("dim"))
    return result.contiguous()


def evaluate_sparse_index_select(cls, node, arguments, context):
    query, keys = arguments[:2]
    topk = node.attrs["topk"]
    if topk > keys.shape[-2]:
        raise EvaluationError("Sparse selection topk exceeds the runtime block count.", node_id=node.id)

    def select(rows, bank):
        scores = rows.float() @ bank.float().transpose(-1, -2)
        return scores.argsort(dim=-1, descending=True, stable=True)[..., :topk].to(context.torch.int32)

    if keys.ndim == 2:
        return select(query, keys)
    offsets = arguments[2].tolist()
    if (len(offsets) != keys.shape[0] + 1 or offsets[0] != 0 or offsets[-1] != query.shape[0]
            or any(start > end for start, end in zip(offsets[:-1], offsets[1:], strict=True))):
        raise EvaluationError("Sparse selection offsets must partition the query rows.", node_id=node.id)
    if keys.shape[0] == 0:
        return query.new_empty((*query.shape[:-1], topk), dtype=context.torch.int32)
    return context.torch.cat([
        select(query[start:end], keys[index])
        for index, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True))
    ])
