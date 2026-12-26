# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from flagmega.abi.states.paged_attention import PagedAttentionState, _scalar_bool, _scalar_int
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.nn.attention import paged_attention_scalar_value
from flagmega.ir.core.model import DType, tensor_type
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.schemas.paged_attention_layout import unpack_split_k_qkv_weight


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


def evaluate_qwen3_paged_attention(cls, node, arguments, context):
    return qwen3_paged_attention(
        cls.value.read(arguments),
        cls.state.read(arguments),
        cls.q_weight.read(arguments),
        cls.k_weight.read(arguments),
        cls.v_weight.read(arguments),
        cls.q_norm_weight.read(arguments),
        cls.k_norm_weight.read(arguments),
        cls.output_weight.read(arguments),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        num_attention_heads=int(node.attrs["num_attention_heads"]),
        num_key_value_heads=int(node.attrs["num_key_value_heads"]),
        head_dim=int(node.attrs["head_dim"]),
        epsilon=float(node.attrs["epsilon"]),
        rope_theta=float(node.attrs["rope_theta"]),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
        torch=context.torch,
    )


def qwen3_paged_attention(
    hidden,
    state,
    q_weight,
    k_weight,
    v_weight,
    q_norm_weight,
    k_norm_weight,
    output_weight,
    *,
    layer_id: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    epsilon: float,
    rope_theta: float,
    advance_sequence: bool = True,
    torch=None,
):
    if torch is None:
        import torch
    if not isinstance(state, PagedAttentionState):
        raise EvaluationError(f"Qwen3 attention state must be PagedAttentionState, got {type(state).__name__}.")
    state.validate()
    if hidden.shape[0] != 1:
        raise EvaluationError("Qwen3 P0 decode attention requires exactly one input token.")
    if (
        state.config.num_kv_heads != num_key_value_heads
        or state.config.head_dim != head_dim
        or state.config.num_layers <= layer_id
    ):
        raise EvaluationError("Paged-attention state config does not match the Qwen3 operation.")

    query = torch.nn.functional.linear(hidden, q_weight).reshape(num_attention_heads, head_dim)
    key = torch.nn.functional.linear(hidden, k_weight).reshape(num_key_value_heads, head_dim)
    value = torch.nn.functional.linear(hidden, v_weight).reshape(num_key_value_heads, head_dim)
    query = _rms_norm(query, q_norm_weight, epsilon)
    key = _rms_norm(key, k_norm_weight, epsilon)
    position = state.sequence_length
    query = _apply_rope(query, position=position, theta=rope_theta)
    key = _apply_rope(key, position=position, theta=rope_theta)
    state.append(
        key,
        value,
        layer_id=layer_id,
        advance_sequence=advance_sequence,
    )
    key_history, value_history = state.gather(
        layer_id=layer_id, length=position + 1
    )

    groups = num_attention_heads // num_key_value_heads
    head_to_kv = torch.arange(num_attention_heads, device=hidden.device) // groups
    expanded_key = key_history[:, head_to_kv, :].permute(1, 0, 2)
    expanded_value = value_history[:, head_to_kv, :].permute(1, 0, 2)
    scores = torch.einsum("hd,hsd->hs", query.float(), expanded_key.float()) * (head_dim ** -0.5)
    probabilities = torch.softmax(scores, dim=-1, dtype=torch.float32).to(dtype=query.dtype)
    attention = torch.einsum("hs,hsd->hd", probabilities, expanded_value)
    merged = attention.reshape(1, num_attention_heads * head_dim)
    return torch.nn.functional.linear(merged, output_weight), state


def _rms_norm(value, weight, epsilon: float):
    normalized = value.float() * torch_rsqrt(value.float().pow(2).mean(dim=-1, keepdim=True) + epsilon)
    return normalized.to(dtype=value.dtype) * weight.to(dtype=value.dtype)


def torch_rsqrt(value):
    # Keeping this helper separate makes the exact cast boundary obvious in IR
    # diagnostics and avoids binding a module-global torch dependency.
    return value.rsqrt()


def _apply_rope(value, *, position: int, theta: float):
    torch = __import__("torch")
    head_dim = value.shape[-1]
    indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=value.device)
    inverse_frequency = theta ** (-indices / head_dim)
    angles = position * inverse_frequency
    frequency = torch.cat((angles, angles), dim=-1)
    cosine = frequency.cos().to(dtype=value.dtype)
    sine = frequency.sin().to(dtype=value.dtype)
    half = head_dim // 2
    rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
    return (value * cosine) + (rotated * sine)


def evaluate_packed_qwen3_paged_attention(cls, node, arguments, context):
    attrs = node.attrs
    q_weight, k_weight, v_weight = unpack_split_k_qkv_weight(
        cls.packed_qkv_weight.read(arguments),
        hidden_size=cls.value.read(arguments).shape[-1],
        num_attention_heads=int(attrs["num_attention_heads"]),
        num_key_value_heads=int(attrs["num_key_value_heads"]),
        head_dim=int(attrs["head_dim"]),
        context_mesh_size=int(attrs["context_mesh_size"]),
        head_mesh_size=int(attrs["head_mesh_size"]),
        block_k=int(attrs["block_k"]),
        n_lane=int(attrs["n_lane"]),
        k_lane=int(attrs["k_lane"]),
    )
    return qwen3_paged_attention(
        cls.value.read(arguments),
        cls.state.read(arguments),
        q_weight,
        k_weight,
        v_weight,
        cls.q_norm_weight.read(arguments),
        cls.k_norm_weight.read(arguments),
        cls.output_weight.read(arguments),
        layer_id=_scalar_int(cls.layer_id.read(arguments)),
        num_attention_heads=int(attrs["num_attention_heads"]),
        num_key_value_heads=int(attrs["num_key_value_heads"]),
        head_dim=int(attrs["head_dim"]),
        epsilon=float(attrs["epsilon"]),
        rope_theta=float(attrs["rope_theta"]),
        advance_sequence=_scalar_bool(cls.advance_sequence.read(arguments)),
        torch=context.torch,
    )
