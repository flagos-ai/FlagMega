# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.dsa_indexer import DsaIndexerState
from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_int
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator
from flagmega.errors import EvaluationError


def _select_cached_groups(node, arguments, context):
    torch = context.torch
    q, state, layer, weights, compress_ape, advance = arguments
    layer = _scalar_int(layer)
    d = q.shape[-1]
    pool, topk = node.attrs["pool_size"], node.attrs["topk"]
    tokens = q.shape[0]
    base = state.sequence_length - (tokens if bool(advance) else 0)
    length = base + tokens
    packed_states = state.history(layer_id=layer, length=length)
    keys = packed_states[:, :d]
    gate_scores = packed_states[:, d:2 * d]
    valid_keys = packed_states[:, -1].bool()
    first = int(torch.nonzero(valid_keys, as_tuple=False)[0].item()) if bool(valid_keys.any()) else length
    pool_count = (length - first + pool - 1) // pool if first < length else 0
    if pool_count:
        offsets = torch.arange(pool_count * pool, device=q.device).reshape(pool_count, pool)
        pool_indices = first + offsets
        safe = pool_indices.clamp(0, max(length - 1, 0))
        grouped_keys = keys[safe]
        grouped_gate = gate_scores[safe]
        grouped_valid = valid_keys[safe] & (pool_indices < length)
        pool_valid = grouped_valid.all(-1)
        logits = grouped_gate.float() + compress_ape.float()[None, :, :]
        logits = logits.masked_fill(~grouped_valid[:, :, None], float("-inf"))
        probabilities = torch.nan_to_num(torch.softmax(logits, dim=1)).to(keys.dtype)
        pool_keys = (probabilities * grouped_keys).sum(dim=1)
        scores = torch.einsum("thd,pd->thp", q.float(), pool_keys.float())
        scores = torch.relu(scores * (d ** -0.5))
        index_scores = (weights.float()[:, :, None] * scores).sum(dim=1)
    else:
        pool_indices = torch.empty((0, pool), dtype=torch.int64, device=q.device)
        pool_valid = torch.empty((0,), dtype=torch.bool, device=q.device)
        index_scores = torch.empty((tokens, 0), dtype=torch.float32, device=q.device)
    visible = torch.zeros((tokens, length), dtype=torch.bool, device=q.device)
    positions = base + torch.arange(tokens, device=q.device)
    visible = (torch.arange(length, device=q.device)[None, :] <= positions[:, None]) & valid_keys[None, :]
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
        selected_indices = torch.empty((tokens, 0), dtype=torch.int64, device=q.device)
    width = topk + (pool - 1 if node.attrs["tail"] else 0)
    result = torch.full((tokens, width), -1, dtype=torch.int32, device=q.device)
    result[:, :min(selected_indices.shape[1], width)] = selected_indices[:, :width].to(torch.int32)
    if node.attrs["tail"] and pool > 1:
        visible_count = visible.sum(-1)
        tail_count = visible_count.remainder(pool)
        tail_start = first + visible_count - tail_count
        offsets = torch.arange(pool - 1, device=q.device)
        tail = tail_start[:, None] + offsets[None, :]
        tail_valid = (offsets[None, :] < tail_count[:, None]) & (tail < length)
        tail = tail.masked_fill(~tail_valid, -1).to(torch.int32)
        begin = topk
        result[:, begin:begin + pool - 1] = tail
    return result


@register_evaluator("nn.sparse_index_select")
def evaluate_sparse_index_select(cls, node, arguments, context):
    query, keys = arguments[:2]
    if isinstance(keys, DsaIndexerState):
        return _select_cached_groups(node, arguments, context)
    if isinstance(keys, PagedAttentionState):
        from flagmega.compiler.ops.attention.evaluate import select_pooled_indices

        return select_pooled_indices(node, arguments, context)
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
