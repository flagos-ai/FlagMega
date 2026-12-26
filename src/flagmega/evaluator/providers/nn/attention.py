# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from math import prod

from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_int
from flagmega.abi.states.ragged import query_ranges
from flagmega.errors import EvaluationError
from flagmega.ir.ops.compute_profile import require_host_reference
from flagmega.ir.ops.nn.attention.attention_layout import from_seq_head_dim, to_seq_head_dim
from flagmega.ir.ops.nn.attention.head_window import head_window_view
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.norm.norm_common import repack_default_vector, scalar_dtype, unpack_default_vector
from flagmega.ir.types import VectorType
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_mla_projection(cls, node, arguments, context):
    torch = context.torch
    source_type = tensor_of(context.types[cls.value.read(node.inputs)])
    x = cls.value.read(arguments).reshape(source_type.shape[0].fixed_value, source_type.shape[1].fixed_value, -1)
    weight = cls.weight.read(arguments)
    scale = cls.scale.read(arguments)
    if scale is not None:
        expanded = scale.repeat_interleave(node.attrs["weight_block_n"], 0).repeat_interleave(
            node.attrs["weight_block_k"], 1
        )
        weight = (weight.float() * expanded[: weight.shape[0], : weight.shape[1]]).bfloat16()
    heads = x.shape[1]
    qk, value_dim = node.attrs["qk_head_dim"], node.attrs["value_head_dim"]
    weight = weight.reshape(heads, qk + value_dim, -1)
    selected = weight[:, :qk] if node.attrs["direction"] == "absorb_query" else weight[:, qk:].transpose(1, 2)
    result = torch.bmm(x.transpose(0, 1).float(), selected.float()).bfloat16().transpose(0, 1).contiguous()
    lanes = node.attrs["output_lanes"]
    return result.reshape(*result.shape[:-1], result.shape[-1] // prod(lanes), *lanes) if lanes else result


def evaluate_rms_norm_ro_pe(cls, node, arguments, context):
    value, weight, cos, sin, *bias = (
        unpack_default_vector(arg, tensor_of(context.types[source]))
        for arg, source in zip(arguments, node.inputs, strict=True)
    )
    attrs = node.attrs
    value = head_window_view(value, node.attrs.get("value_window"))
    if "input_round_dtype" in attrs:
        value = value.to(getattr(context.torch, attrs["input_round_dtype"]))
    squares = value.float().square()
    if attrs.get("compute_profile") == "ggml_f32_v1":
        variance = squares.double().mean(-1, keepdim=True).float()
        rstd = (variance + attrs["epsilon"]).sqrt().reciprocal()
    else:
        rstd = (squares.mean(-1, keepdim=True) + attrs["epsilon"]).rsqrt()
    norm = value.float() * rstd
    if attrs.get("round_before_scale"):
        norm = norm.to(value.dtype).float()
    norm = norm * (weight.float() + attrs.get("weight_bias", 0.0))
    if bias:
        norm = norm + bias[0].float()
    result_type = tensor_of(node.type)
    dtype = getattr(context.torch, scalar_dtype(result_type.dtype).value)
    rope_dtype = getattr(
        context.torch,
        attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or scalar_dtype(result_type.dtype).value,
    )
    rotary_dim = attrs.get("rotary_dim") or norm.shape[-1]
    if cos.shape[-1] * 2 == rotary_dim:
        cos, sin = (context.torch.cat((table, table), dim=-1) for table in (cos, sin))
    result = RoPE.apply_rotary(norm.to(rope_dtype), cos, sin, attrs.get("rotary_dim"), context.torch).to(dtype)
    return repack_default_vector(result, result_type)


def evaluate_ro_pe(cls, node, arguments, context):
    value = cls.input.read(arguments)
    return cls.apply_rotary(value, cls.cos.read(arguments), cls.sin.read(arguments),
                            node.attrs.get("rotary_dim"), context.torch)


def _evaluate_paged_attention(cls, node, arguments, context, *, probability_rounding):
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
    )
    if isinstance(query_type.dtype, VectorType):
        from flagmega.ir.schemas.paged_attention_layout import pack_dim_from_scalar

        result = pack_dim_from_scalar(
            result,
            query_type.dtype,
            tuple(node.attrs["layout"]).index("dim"),
        )
    return result.contiguous()

def evaluate_paged_attention(cls, node, arguments, context):
    return _evaluate_paged_attention(cls,
        node, arguments, context,
        probability_rounding=node.attrs.get("probability_rounding", "normalized"),
    )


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
        batches = ((0, 0, query_value.shape[0], base_position + query_value.shape[0]),)
    results = []
    for seq, begin, end, length in batches:
        keys, values = state.gather(layer_id=layer_id, length=length, sequence=seq)
        results.append(_attend_query_chunk(
            query_value[begin:end], keys, values, scale=scale, context=context,
            probability_rounding=probability_rounding, softmax_block_size=softmax_block_size,
            softmax_traversal=softmax_traversal,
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
                        probability_rounding, softmax_block_size, softmax_traversal):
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
                    from flagmega.evaluator.math_ref.fp_emulation.attention import probability as online_probability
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
                from flagmega.evaluator.math_ref.fp_emulation.attention import normalize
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


def evaluate_qsa_indexer(cls, node, arguments, context):
    torch = context.torch
    query, state, layer, norm = arguments
    base = int(state.slot_mapping[0].item())
    block = int(node.attrs.get("query_block", 1))
    rows = []
    for start in range(0, query.shape[0], block):
        end = min(start + block, query.shape[0])
        if block == 1:
            rows.append(_evaluate_qsa_row(torch, query[start], state, layer, norm, node.attrs, base + start + 1))
            continue
        mean = query[start:end].float().mean(dim=0)
        rank_length = base + end
        for i in range(start, end):
            rows.append(_evaluate_qsa_row(torch, mean, state, layer, norm, node.attrs, base + i + 1,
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
    pooled = RoPE.apply_rotary(pooled, phase.cos(), phase.sin(), rotary_dim, torch)
    scores = (query.float() @ pooled.float().T).relu().sum(dim=0) * dim**-0.5
    selected = scores.argsort(descending=True, stable=True)[:budget // ratio]
    if attrs.get("selection_order") == "index":
        selected = selected.sort().values
    tokens = selected[:, None] * ratio + torch.arange(ratio, device=query.device)[None, :]
    tokens = torch.where(selected[:, None] < own, tokens, torch.full_like(tokens, -1))
    output[0, :budget] = tokens.flatten()
    output[0, budget:budget + tail] = torch.arange(length - tail, length, device=query.device)
    return output



def evaluate_paged_attention_split(cls, node, arguments, context):
    return _evaluate_paged_attention(cls,node, arguments, context, probability_rounding="none")



from flagmega.evaluator.providers.nn.attention_decode import (  # noqa: E402
    evaluate_gqa_decode_attn,
    evaluate_packed_qwen3_paged_attention,
    evaluate_qwen3_paged_attention,
    evaluate_sm90_pdl_frontend_rms_qkv_proj,
    evaluate_sm90_pdl_frontend_rope_kv_cache_gqa_decode,
)
from flagmega.evaluator.providers.nn.attention_decode import (
    qwen3_paged_attention as qwen3_paged_attention,
)
from flagmega.evaluator.providers.nn.attention_rotary import (  # noqa: E402
    evaluate_qkv_rope_with_cache,
    evaluate_rotary_cache_table,
    evaluate_rotary_embedding,
    evaluate_update_paged_attention_kv_cache,
    evaluate_update_paged_attention_kv_cache_pair,
)
from flagmega.evaluator.providers.nn.attention_sparse import (  # noqa: E402
    evaluate_dsa_indexer,
    evaluate_dsa_paged_attention,
    evaluate_dsa_paged_attention_gated,
    evaluate_sparse_index_select,
)

HANDLERS = {
    "nn.sparse_index_select": evaluate_sparse_index_select,
    "nn.dsa_paged_attention_gated": evaluate_dsa_paged_attention_gated,
    "nn.mla_projection": evaluate_mla_projection,
    "nn.rms_norm_rope": evaluate_rms_norm_ro_pe,
    "nn.rope": evaluate_ro_pe,
    "ftt.paged_attention_split": evaluate_paged_attention_split,
    "nn.dsa_indexer": evaluate_dsa_indexer,
    "nn.dsa_paged_attention": evaluate_dsa_paged_attention,
    "nn.gqa_decode_attn": evaluate_gqa_decode_attn,
    "nn.packed_qwen3_paged_attention": evaluate_packed_qwen3_paged_attention,
    "nn.paged_attention": evaluate_paged_attention,
    "nn.qkv_rope_with_cache": evaluate_qkv_rope_with_cache,
    "nn.qsa_indexer": evaluate_qsa_indexer,
    "nn.qwen3_paged_attention": evaluate_qwen3_paged_attention,
    "nn.rms_qkv_proj": evaluate_sm90_pdl_frontend_rms_qkv_proj,
    "nn.rope_kv_cache_gqa_decode": evaluate_sm90_pdl_frontend_rope_kv_cache_gqa_decode,
    "nn.rotary_cache_table": evaluate_rotary_cache_table,
    "nn.rotary_embedding": evaluate_rotary_embedding,
    "nn.update_paged_attention_kv_cache": evaluate_update_paged_attention_kv_cache,
    "nn.update_paged_attention_kv_cache_pair": evaluate_update_paged_attention_kv_cache_pair,
}
