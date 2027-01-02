# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_int
from flagmega.abi.states.ragged import query_ranges
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator, register_evaluator_helper
from flagmega.errors import EvaluationError
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.attention.attention_layout import from_seq_head_dim, to_seq_head_dim
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def _evaluate_paged_attention(cls, node, arguments, context, *, probability_rounding, allow_committed_last_query=False):
    require_host_reference(node)
    query_type = tensor_of(context.types[cls.q.read(node.inputs)])
    result = paged_attention_scalar_value(
        cls.q.read(arguments),
        query_type,
        cls.state.read(arguments),
        cls.layer_id.read(arguments),
        scale=float(node.attrs["scale"]),
        layout=tuple(node.attrs["layout"]),
        context=context,
        probability_rounding=probability_rounding,
        softmax_block_size=node.attrs.get("softmax_block_size", 64),
        softmax_traversal=node.attrs.get("softmax_traversal", "forward"),
        indices=arguments[3] if len(arguments) == 4 and not allow_committed_last_query else None,
        allow_committed_last_query=allow_committed_last_query,
    )
    if isinstance(query_type.dtype, VectorType):
        from flagmega.ir.schemas.paged_attention_layout import pack_dim_from_scalar

        result = pack_dim_from_scalar(
            result,
            query_type.dtype,
            tuple(node.attrs["layout"]).index("dim"),
        )
    return result.contiguous()

@register_evaluator("nn.paged_attention")
def evaluate_paged_attention(cls, node, arguments, context):
    return _evaluate_paged_attention(cls,
        node, arguments, context,
        probability_rounding=node.attrs.get("probability_rounding", "normalized"),
    )


@register_evaluator("nn.gated_paged_attention")
def evaluate_gated_paged_attention(cls, node, arguments, context):
    attended = _evaluate_paged_attention(
        cls, node, arguments, context, probability_rounding=node.attrs.get("probability_rounding", "normalized"),
        allow_committed_last_query=True,
    )
    return attended * context.torch.sigmoid(cls.gate.read(arguments))


@register_evaluator_helper
def paged_attention_scalar_value(
    query_value,
    query_type,
    state,
    layer_id_value,
    *,
    scale: float,
    layout: tuple[str, str, str],
    context,
    probability_rounding="normalized",
    softmax_block_size=64,
    softmax_traversal="forward",
    indices=None,
    allow_committed_last_query=False,
):
    """Evaluate attention as scalar elements, independent of vector packing."""

    from flagmega.ir.schemas.paged_attention_layout import unpack_dim_to_scalar

    query_value = unpack_dim_to_scalar(
        query_value, query_type, layout.index("dim")
    )
    query_value = to_seq_head_dim(query_value, layout)
    if query_value.ndim != 3 or query_value.shape[0] == 0:
        raise EvaluationError("PagedAttention requires a nonempty [seq, head, dim] query chunk.")
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError("PagedAttention state must evaluate to PagedAttentionState.")
    state.validate()
    layer_id = _scalar_int(layer_id_value)
    if state.config.is_ragged:
        ranges = query_ranges(state.query_start_loc, state.seq_lens.numel(), query_value.shape[0])
        batches = tuple((seq, begin, end, length) for seq, ((begin, end), length) in
                        enumerate(zip(ranges, state.seq_lens.tolist(), strict=True)))
    else:
        base_position = int(state.slot_mapping[0].item())
        if base_position < 0:
            raise EvaluationError("PagedAttention query chunk base must be non-negative.")
        tokens = query_value.shape[0]
        if allow_committed_last_query and tokens == 1 and int(state.query_start_loc[0]) == 0:
            chunk_rows = int(state.query_start_loc[1])
            if chunk_rows > 1 and state.sequence_length == base_position + chunk_rows:
                base_position = state.sequence_length - 1
        batches = ((0, 0, tokens, base_position + tokens),)
    results = []
    for seq, begin, end, length in batches:
        keys, values = state.gather(layer_id=layer_id, length=length, sequence=seq)
        results.append(_attend_query_chunk(
            query_value[begin:end], keys, values, scale=scale, context=context,
            probability_rounding=probability_rounding, softmax_block_size=softmax_block_size,
            softmax_traversal=softmax_traversal,
            indices=None if indices is None else indices[begin:end],
        ))
    result = context.torch.cat(results) if len(results) > 1 else results[0]
    return from_seq_head_dim(result, layout).contiguous()


def _online_fp16_row(torch, query, keys, values, length, scale, block):
    """One query row's attention with the online softmax in FP16 (llama.cpp's flash-attention form)."""
    half = torch.float16
    scale2 = (
        torch.tensor(scale, dtype=torch.float32) * torch.tensor(1.4426950408889634, dtype=torch.float32)
    ).to(half).float()
    heads = query.shape[0]
    maximum = torch.full((heads, 1), -float("inf"), device=query.device, dtype=torch.float32)
    denominator = torch.zeros_like(maximum)
    accumulator = torch.zeros(query.shape, device=query.device, dtype=torch.float32)
    for start in range(0, length, block):
        stop = min(start + block, length)
        score = torch.einsum("hd,hsd->hs", query.to(half).float(), keys[:, start:stop].float())
        score = (score.to(half).float() * scale2).to(half).float()
        updated = torch.maximum(maximum, score.max(-1, keepdim=True).values)
        probability = torch.exp2((score - updated).to(half).float()).to(half).float()
        correction = torch.exp2(maximum - updated)
        denominator = denominator * correction + probability.sum(-1, keepdim=True)
        accumulator = accumulator * correction + torch.einsum(
            "hs,hsd->hd", probability, values[:, start:stop].float(),
        ).to(half).float()
        maximum = updated
    return (accumulator / denominator).to(query.dtype)


def _attend_query_chunk(query_value, key_history, value_history, *, scale, context,
                        probability_rounding, softmax_block_size, softmax_traversal, indices=None):
    tokens, query_heads, head_dim = query_value.shape
    base_position = key_history.shape[0] - tokens
    kv_heads = key_history.shape[1]
    if query_heads % kv_heads or head_dim != key_history.shape[2]:
        raise EvaluationError("PagedAttention query shape disagrees with cache config.")
    groups = query_heads // kv_heads
    head_to_kv = context.torch.arange(query_heads, device=query_value.device) // groups
    expanded_key = key_history[:, head_to_kv, :].permute(1, 0, 2)
    expanded_value = value_history[:, head_to_kv, :].permute(1, 0, 2)
    results = []
    for row, query in enumerate(query_value):
        length = base_position + row + 1
        if indices is not None:
            visible = indices[row].long()
            visible = visible[(visible >= 0) & (visible < length)]
            if not visible.numel():
                raise EvaluationError("Sparse paged attention selected no visible key.")
            keys, values = expanded_key[:, visible], expanded_value[:, visible]
            scores = context.torch.einsum("hd,hsd->hs", query.float(), keys.float()) * scale
            probabilities = scores.softmax(dim=-1).to(query.dtype)
            results.append(context.torch.einsum("hs,hsd->hd", probabilities.float(), values.float()).to(query.dtype))
            continue
        if probability_rounding == "online_fp16":
            results.append(_online_fp16_row(context.torch, query, expanded_key, expanded_value, length, scale,
                                            softmax_block_size))
            continue
        if probability_rounding == "online_bf16":
            torch = context.torch
            maximum = torch.full((query_heads, 1), -float("inf"), device=query.device, dtype=torch.float32)
            denominator = torch.zeros_like(maximum)
            accumulator = torch.zeros_like(query, dtype=torch.float32)
            starts = range(0, length, softmax_block_size)
            if softmax_traversal == "reverse":
                starts = reversed(starts)
            for start in starts:
                keys = expanded_key[:, start:min(start + softmax_block_size, length)]
                values = expanded_value[:, start:min(start + softmax_block_size, length)]
                valid = keys.shape[1]
                if query.is_cuda and valid < softmax_block_size:
                    # Retain the declared MMA tile for a causal tail. A short
                    # GEMM can select a different accumulation schedule even
                    # when all products have the same BF16 operand dtype.
                    padding = (0, 0, 0, softmax_block_size - valid)
                    keys = torch.nn.functional.pad(keys, padding)
                    values = torch.nn.functional.pad(values, padding)
                score = (torch.bmm(query[:, None, :], keys.transpose(1, 2), out_dtype=torch.float32).squeeze(1)
                         if query.is_cuda else torch.einsum("hd,hsd->hs", query.float(), keys.float())) * scale
                if query.is_cuda and valid < softmax_block_size:
                    score = score.masked_fill(torch.arange(softmax_block_size, device=query.device)[None, :] >= valid,
                                              -float("inf"))
                updated = torch.maximum(maximum, score.max(-1, keepdim=True).values)
                previous_scale = torch.exp2((maximum - updated) * 1.4426950408889634)
                if query.is_cuda:
                    from flagmega.compiler.core.evaluator.math_ref.fp_emulation.attention import (
                        probability as online_probability,
                    )
                    probability = online_probability(score, updated)
                else:
                    probability = torch.exp2(score * 1.4426950408889634 - updated * 1.4426950408889634)
                denominator = denominator * previous_scale + probability.sum(-1, keepdim=True)
                accumulator = accumulator * previous_scale
                if query.is_cuda:
                    accumulator = torch.baddbmm(accumulator[:, None, :], probability.bfloat16()[:, None, :],
                                               values, out_dtype=torch.float32).squeeze(1)
                else:
                    accumulator += torch.einsum("hs,hsd->hd", probability.bfloat16().float(), values.float())
                maximum = updated
            if query.is_cuda:
                from flagmega.compiler.core.evaluator.math_ref.fp_emulation.attention import normalize
                result = normalize(accumulator, denominator)
            else:
                result = accumulator / denominator
            results.append(result.to(query.dtype))
            continue
        scores = context.torch.einsum(
            "hd,hsd->hs", query.float(), expanded_key[:, :length].float()
        ) * scale
        probabilities = context.torch.softmax(scores, dim=-1, dtype=context.torch.float32)
        values = expanded_value[:, :length]
        if probability_rounding == "none":
            # Fused online GQA keeps probabilities and the PV accumulator in FP32.
            attended = context.torch.einsum("hs,hsd->hd", probabilities, values.float()).to(query.dtype)
        else:
            probabilities = probabilities.to(query.dtype)
            if probabilities.dtype != values.dtype:
                attended = context.torch.einsum("hs,hsd->hd", probabilities.float(), values.float()).to(query.dtype)
            else:
                attended = context.torch.einsum("hs,hsd->hd", probabilities, values)
        results.append(attended)
    return context.torch.stack(results)


def select_pooled_indices(node, arguments, context):
    torch = context.torch
    query, state, layer, norm = arguments
    base = int(state.slot_mapping[0].item())
    attrs = {**node.attrs, "compress_ratio": node.attrs["pool_size"], "token_budget": node.attrs["topk"]}
    block = int(node.attrs.get("query_block", 1))
    rows = []
    for start in range(0, query.shape[0], block):
        end = min(start + block, query.shape[0])
        if block == 1:
            rows.append(_evaluate_qsa_row(torch, query[start], state, layer, norm, attrs, base + start + 1))
            continue
        mean = query[start:end].float().mean(dim=0)
        rank_length = base + end
        for i in range(start, end):
            rows.append(_evaluate_qsa_row(torch, mean, state, layer, norm, attrs, base + i + 1,
                                          rank_length=rank_length))
    return torch.cat(rows, dim=0)


def _evaluate_qsa_row(torch, query, state, layer, norm, attrs, length, *, rank_length=None):
    ratio = attrs["compress_ratio"]
    budget = attrs["token_budget"]
    complete, tail = divmod(length, ratio)
    output = torch.full((1, budget + ratio - 1), -1, dtype=torch.int32, device=query.device)
    if complete * ratio <= budget:
        output[0, :length] = torch.arange(length, device=query.device, dtype=torch.int32)
        return output
    own = complete
    complete = complete if rank_length is None else rank_length // ratio

    keys, _ = state.gather(layer_id=_scalar_int(layer), length=complete * ratio)
    dim = keys.shape[-1]
    pooled = keys.reshape(complete, ratio, dim).float().mean(dim=1).to(keys.dtype).float()
    pooled = (pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + attrs["epsilon"])
              * (1 + norm.float())).to(keys.dtype)
    rotary_dim = attrs["rotary_dim"]
    starts = torch.arange(complete, device=query.device) * ratio
    # Round the inverse frequency once, before applying the position in FP32.
    exponent = -torch.arange(0, rotary_dim, 2, dtype=torch.float64, device=query.device) / rotary_dim
    inv = (attrs["theta"] ** exponent).float()
    phase = (starts[:, None] * inv).repeat(1, 2)
    prefix = pooled[..., :rotary_dim].float()
    left, right = prefix.chunk(2, dim=-1)
    rotated = torch.cat((-right, left), dim=-1)
    rotated = (prefix * phase.cos() + rotated * phase.sin()).to(pooled.dtype)
    pooled = torch.cat((rotated, pooled[..., rotary_dim:]), dim=-1)
    scores = (query.float() @ pooled.float().T).relu().sum(dim=0) * dim**-0.5
    selected = scores.argsort(descending=True, stable=True)[:budget // ratio]
    if attrs.get("selection_order") == "index":
        selected = selected.sort().values
    tokens = selected[:, None] * ratio + torch.arange(ratio, device=query.device)[None, :]
    tokens = torch.where(selected[:, None] < own, tokens, torch.full_like(tokens, -1))
    output[0, :budget] = tokens.flatten()
    output[0, budget:budget + tail] = torch.arange(length - tail, length, device=query.device)
    return output


from flagmega.compiler.ops.attention.evaluate_rotary import (  # noqa: E402
    evaluate_rotary_cache_table as evaluate_rotary_cache_table,
)
from flagmega.compiler.ops.attention.evaluate_rotary import (  # noqa: E402
    evaluate_rotary_embedding as evaluate_rotary_embedding,
)
from flagmega.compiler.ops.attention.evaluate_rotary import (  # noqa: E402
    evaluate_update_paged_attention_kv_cache as evaluate_update_paged_attention_kv_cache,
)
from flagmega.compiler.ops.attention.evaluate_sparse import (  # noqa: E402
    evaluate_sparse_index_select as evaluate_sparse_index_select,
)


@register_evaluator("nn.scaled_dot_product_attention")
def evaluate_sdpa(_op_def, node, arguments, context):
    torch = context.torch
    if len(arguments) == 6:
        q, k, v, pk_ring, pv_ring, bounds = arguments
        start = int(bounds[0].item())
        limit = int(bounds[1].item())
        if limit > start:
            cap = int(pk_ring.shape[0])
            order = torch.arange(start, limit, dtype=torch.int64, device=pk_ring.device) % cap
            k = torch.cat((pk_ring.index_select(0, order), k), dim=0)
            v = torch.cat((pv_ring.index_select(0, order), v), dim=0)
    elif len(arguments) == 5:
        q, k, v, pk, pv = arguments
        k = torch.cat((pk, k), dim=0)
        v = torch.cat((pv, v), dim=0)
    else:
        q, k, v = arguments
    heads, kv_heads, dim = q.shape[1], k.shape[1], q.shape[2]
    scale = float(node.attrs.get("scale") or (dim ** -0.5))
    causal = bool(node.attrs.get("causal", False))
    k_exp = k.repeat_interleave(heads // kv_heads, dim=1) if kv_heads != heads else k
    v_exp = v.repeat_interleave(heads // kv_heads, dim=1) if kv_heads != heads else v
    qf = q.transpose(0, 1).float()
    kf = k_exp.transpose(0, 1).float()
    vf = v_exp.transpose(0, 1).float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    if causal:
        m_len, n_len = q.shape[0], k.shape[0]
        q_pos = torch.arange(m_len, device=q.device)[:, None]
        k_pos = torch.arange(n_len, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > (n_len - m_len) + q_pos, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, vf).transpose(0, 1).to(q.dtype)


@register_evaluator("nn.rope")
def evaluate_rope(_op_def, node, arguments, context):
    torch = context.torch
    value, table = arguments
    rows, heads, width = value.shape
    half = table.shape[2]
    rotary_dim = half * 2
    interleaved = bool(node.attrs.get("interleaved", False))
    round_products = bool(node.attrs.get("round_products", False))
    prefix = value[..., :rotary_dim]
    if interleaved:
        pairs = prefix.reshape(rows, heads, half, 2)
        a, b = pairs[..., 0], pairs[..., 1]
    else:
        a, b = prefix[..., :half], prefix[..., half:]
    work_dtype = value.dtype if round_products else table.dtype
    a, b = a.to(work_dtype), b.to(work_dtype)
    cos = table[:, 0:1, :].to(work_dtype)
    sin = table[:, 1:2, :].to(work_dtype)
    real = a * cos - b * sin
    imag = b * cos + a * sin
    if interleaved:
        out = torch.stack((real, imag), dim=-1).reshape(rows, heads, rotary_dim)
    else:
        out = torch.cat((real, imag), dim=-1)
    out = out.to(value.dtype)
    if rotary_dim < width:
        out = torch.cat((out, value[..., rotary_dim:]), dim=-1)
    return out
