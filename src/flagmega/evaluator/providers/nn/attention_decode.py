# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.paged_attention import _scalar_bool, _scalar_int
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.nn.attention import paged_attention_scalar_value
from flagmega.ir.core.model import DType, tensor_type
from flagmega.ir.ops.nn.attention.rope import RoPE


def evaluate_gqa_decode_attn(cls, node, arguments, context):
    query, gate, key, value, q_weight, k_weight, cosine, sine, state, layer, advance = arguments

    epsilon = node.attrs.get("epsilon", 1e-6)
    scale = node.attrs.get("scale") or query.shape[-1] ** -0.5
    rotary_dim = cosine.shape[-1]

    def norm_rope(x, weight):
        wide = x.float()
        norm = (wide * context.torch.rsqrt(wide.square().mean(-1, keepdim=True) + epsilon)
                * weight).to(x.dtype)
        return RoPE.apply_rotary(norm, cosine, sine, rotary_dim, context.torch)

    query = norm_rope(query, q_weight)
    state.append(norm_rope(key, k_weight), value, layer_id=_scalar_int(layer), advance_sequence=_scalar_bool(advance))
    # Decode-1 keeps its legacy evaluator rounding. Multi-row decode uses FP32 online softmax and PV.
    attended = paged_attention_scalar_value(
        query, tensor_type(DType.BFLOAT16, tuple(query.shape)), state, layer,
        scale=scale, layout=("seq", "head", "dim"), context=context,
        probability_rounding="normalized" if query.shape[0] == 1 else "none",
    )
    return (attended.to(gate.dtype) * gate.float().sigmoid().to(gate.dtype)), state


def evaluate_sm90_pdl_frontend_rms_qkv_proj(cls, node, arguments, context):
    hidden, norm, *weights = arguments[:5]
    wide = hidden.float()
    normalized = wide * (wide.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    if node.attrs["round_before_scale"]:
        normalized = normalized.to(hidden.dtype).float()
    normalized = (normalized * norm.float()).to(hidden.dtype).float()
    outputs = tuple((normalized @ weight.float().T).to(hidden.dtype) for weight in weights)
    if len(arguments) == 5:
        return outputs
    cosine, sine, state, layer = arguments[5:]
    dim = state.config.head_dim
    query, key, value = (output.reshape(1, -1, dim) for output in outputs)
    rotary = cosine.shape[-1]
    query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
    key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
    state.append(key, value, layer_id=_scalar_int(layer), advance_sequence=False)
    return query, state


def evaluate_sm90_pdl_frontend_rope_kv_cache_gqa_decode(cls, node, arguments, context):
    query, key, value, cosine, sine, state, layer, advance = arguments
    layer = _scalar_int(layer)
    if key is None:
        position = state.sequence_length
        state.validate()
        state._validate_layer(layer)
        if position >= state.config.max_sequence_length:
            raise EvaluationError("Paged-attention cache capacity is exhausted.")
        state._validate_page_table(position + 1)
    else:
        rotary = cosine.shape[-1]
        query = RoPE.apply_rotary(query, cosine, sine, rotary, context.torch)
        key = RoPE.apply_rotary(key, cosine, sine, rotary, context.torch)
        position = state.append(key, value, layer_id=layer, advance_sequence=_scalar_bool(advance))
    torch = context.torch
    tokens = torch.arange(position + 1, device=query.device)
    pages = state.block_table[0, tokens // state.config.block_size].long()
    offsets = tokens % state.config.block_size
    cache = state.kv_caches[pages, layer, :, offsets].flatten(-2).float()
    keys, values = cache.unbind(1)
    replication = query.shape[1] // keys.shape[1]
    keys = keys.repeat_interleave(replication, dim=1)
    values = values.repeat_interleave(replication, dim=1)
    scale = node.attrs["scale"] or query.shape[-1] ** -0.5
    scores = torch.einsum("hd,thd->ht", query[0].float(), keys) * scale
    output = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), values)
    if key is None and _scalar_bool(advance):
        state.slot_mapping[0] = position
        state.query_start_loc[0] = 0
        state.query_start_loc[1] = 1
        state.seq_lens[0] = position + 1
    return output.unsqueeze(0).to(query.dtype), state
