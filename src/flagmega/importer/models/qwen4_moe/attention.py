# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: MIT
"""Build rotary embeddings and sequence-aware attention graphs."""

from __future__ import annotations

from flagmega.importer.blocks.recurrent import gated_delta_net
from flagmega.importer.models.qwen3_5.decoder import rms_norm
from flagmega.ir import DType, F, tensor_type


def linear_attention(value, state, layer_id, weights, config, *, prefix, value_head_order="grouped",
                     packed_projection_q8_1=False, token_states=(), updates=None, kept=None):
    """In a verify step, ``token_states`` receive the convolution state after each token but the last and
    ``updates`` the recurrent updates, which the next step applies. A prefill chunk may end in padding:
    ``kept`` is the last rows of real tokens and a gate offset that keeps padding out of the state."""
    from flagmega.importer.models.qwen4_moe.decoder import (
        PREFILL_MIN_TOKENS,
        _fixed_tokens,
        feature_slice,
        linear,
        weight_rows,
    )

    def w(key):
        return weights[f"linear_attn.{key}"]
    fixed = _fixed_tokens(value)
    view = F.nn.gated_delta_net_state_slice(state, layer_id, name=f"{prefix}_state_view")
    token_views = tuple(F.nn.gated_delta_net_state_slice(item, layer_id, name=f"{prefix}_token_state_{t}_view")
                        for t, item in enumerate(token_states))
    fused_gates = "linear_attn.in_proj_qkvzba.weight" in weights
    if fused_gates:
        qkvzba = linear(value, w("in_proj_qkvzba.weight"), name=f"{prefix}_qkvzba")
        z_end = config.conv_dim + config.value_dim
        b_end = z_end + config.num_value_heads
        qkv = feature_slice(qkvzba, 0, config.conv_dim)
        z = feature_slice(qkvzba, config.conv_dim, z_end)
        b_gate, a_gate = feature_slice(qkvzba, z_end, b_end), feature_slice(qkvzba, b_end, None)
    elif ("linear_attn.in_proj_qkvz.weight" in weights and fixed is not None and fixed > 1
          and w("in_proj_qkvz.weight").metadata.get("gguf_encoding")):
        joint = w("in_proj_qkvz.weight")
        qkv = linear(value, weight_rows(joint, 0, config.conv_dim), name=f"{prefix}_qkv")
        z = linear(value, weight_rows(joint, config.conv_dim, joint.type.shape[0].fixed_value), name=f"{prefix}_z")
    elif "linear_attn.in_proj_qkvz.weight" in weights:
        qkvz = linear(value, w("in_proj_qkvz.weight"), name=f"{prefix}_qkvz")
        qkv, z = feature_slice(qkvz, 0, config.conv_dim), feature_slice(qkvz, config.conv_dim, None)
    else:
        qkv = linear(value, w("in_proj_qkv.weight"), name=f"{prefix}_qkv")
        z = linear(value, w("in_proj_z.weight"), name=f"{prefix}_z")
    convolution = F.nn.gated_delta_net_convolution(
        qkv, view, F.tensors.cast(w("conv1d.weight"), qkv.type.dtype), token_states=token_views,
        conv_kernel_size=config.conv_kernel_size,
        round_products=False, round_before_activation=False, name=f"{prefix}_convolution",
        accumulation_order="chronological" if packed_projection_q8_1 else "current_first")
    convolved, view = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    if kept is not None:
        last = kept[0].type.shape[0].fixed_value
        rows = F.tensors.slice(kept[0], starts=(last - config.conv_kernel_size + 1,), ends=(last,), axes=(0,))
        tail = F.nn.gated_delta_net_convolution(
            F.nn.embedding(rows, qkv, name=f"{prefix}_kept_qkv"), view,
            F.tensors.cast(w("conv1d.weight"), qkv.type.dtype), conv_kernel_size=config.conv_kernel_size,
            round_products=False, round_before_activation=False, name=f"{prefix}_kept_convolution",
            accumulation_order="chronological" if packed_projection_q8_1 else "current_first")
        view = F.tensors.get_item(tail, 1, name=f"{prefix}_kept_state")
    preprojected = fused_gates
    if "linear_attn.in_proj_ba.weight" in weights:
        ba = linear(value, w("in_proj_ba.weight"), name=f"{prefix}_gate_projection")
        b_gate = feature_slice(ba, 0, config.num_value_heads)
        a_gate = feature_slice(ba, config.num_value_heads, None)
        preprojected = True
    elif not fused_gates:
        b_weight, a_weight = w("in_proj_b.weight"), w("in_proj_a.weight")
        preprojected = isinstance(b_weight, tuple) or b_weight.metadata.get("bf16_weight_fp32_gemv", False)
        if (packed_projection_q8_1 and not preprojected and value.type.dtype == DType.FLOAT32
                and fixed is not None and fixed >= PREFILL_MIN_TOKENS
                and all(item.type.dtype == DType.FLOAT32 and not item.metadata.get("gguf_encoding")
                        for item in (b_weight, a_weight))):
            preprojected = True
        preprojected = preprojected or kept is not None
        if preprojected:
            b_gate = linear(value, b_weight, name=f"{prefix}_beta_projection")
            a_gate = linear(value, a_weight, name=f"{prefix}_decay_projection")
        else:
            b_gate, a_gate = b_weight, a_weight
    if kept is not None:
        b_gate, a_gate = (F.math.add(gate, F.tensors.cast(kept[1], gate.type.dtype)) for gate in (b_gate, a_gate))
    a_log, dt_bias, norm_weight = (w("A_log"), w("dt_bias"), w("norm.weight"))
    if value.type.dtype == DType.FLOAT32:
        a_log, dt_bias, norm_weight = (
            F.tensors.cast(item, DType.FLOAT32) for item in (a_log, dt_bias, norm_weight)
        )
    recurrent = gated_delta_net(
        view, convolved, z, value, b_gate, a_gate,
        a_log, dt_bias, norm_weight,
        state_out=None if updates is None else F.nn.gated_delta_net_state_slice(
            updates, layer_id, name=f"{prefix}_updates_view"),
        deferred_updates=updates is not None, num_key_heads=config.num_key_heads,
        num_value_heads=config.num_value_heads, key_head_dim=config.key_head_dim,
        value_head_dim=config.value_head_dim, epsilon=config.epsilon, qk_norm_mode="add",
        packed_projection_q8_1=packed_projection_q8_1 and not preprojected, round_beta=not packed_projection_q8_1,
        qk_norm_epsilon=1e-6, output_gate="sigmoid", norm_math_mode="accurate", value_head_order=value_head_order,
        b_weight_encoding=None if preprojected else b_gate.metadata.get("gguf_encoding"),
        a_weight_encoding=None if preprojected else a_gate.metadata.get("gguf_encoding"),
        preprojected_gates=preprojected, name=f"{prefix}_recurrent")
    return linear(F.tensors.get_item(recurrent, 0), w("out_proj.weight"), name=f"{prefix}_attention_output")


def full_attention(value, paged, index_cache, layer_id, advance, cosine, sine, weights, config, *, prefix,
                   cache_dtype=DType.BFLOAT16, contiguous_query_gate=False, bf16_norm_boundaries=False,
                   qsa_query_block=1):
    from flagmega.importer.models.qwen4_moe.decoder import _fixed_tokens, as_bf16, feature_slice, linear

    def w(key):
        return weights[f"self_attn.{key}"]
    tokens = value.type.shape[0]
    d = config.head_dim
    merged_index = "self_attn.qkv_index_proj.weight" in weights
    merged = merged_index or "self_attn.qkv_proj.weight" in weights
    if merged:
        projection = "qkv_index_proj" if merged_index else "qkv_proj"
        qkv_index = linear(value, w(f"{projection}.weight"), name=f"{prefix}_{projection.removesuffix('_proj')}")
        query_end = 2 * config.query_size
        key_end = query_end + config.num_key_value_heads * d
        value_end = key_end + config.num_key_value_heads * d
    if contiguous_query_gate:
        query = feature_slice(qkv_index, 0, config.query_size)
        gate = feature_slice(qkv_index, config.query_size, query_end)
    elif "self_attn.gate_proj.weight" not in weights:
        qg = (feature_slice(qkv_index, 0, query_end) if merged else
              linear(value, w("q_proj.weight"), name=f"{prefix}_qg"))
        qg = F.tensors.reshape(qg, (tokens, config.num_attention_heads, 2, d))
        query, gate = (F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)) for i in range(2))
    else:
        query = linear(value, w("q_proj.weight"), name=f"{prefix}_query")
        gate = linear(value, w("gate_proj.weight"), name=f"{prefix}_gate")
    query, gate = (F.tensors.reshape(x, (tokens, config.num_attention_heads, d)) for x in (query, gate))
    kv_shape = (tokens, config.num_key_value_heads, d)
    key = F.tensors.reshape(feature_slice(qkv_index, query_end, key_end) if merged else
                            linear(value, w("k_proj.weight"), name=f"{prefix}_key"), kv_shape)
    val = F.tensors.reshape(feature_slice(qkv_index, key_end, value_end) if merged else
                            linear(value, w("v_proj.weight"), name=f"{prefix}_value"), kv_shape)
    index_dim = config.indexer_head_dim
    if merged_index or "self_attn.indexer.index_qk_proj.weight" in weights:
        qk = (feature_slice(qkv_index, value_end, None) if merged_index else
              linear(value, w("indexer.index_qk_proj.weight"), name=f"{prefix}_index_qk"))
        split = config.indexer_n_heads * index_dim
        index_query = feature_slice(qk, 0, split)
        raw_key = feature_slice(qk, split, None)
    else:
        index_query = linear(value, w("indexer.q_proj.weight"), name=f"{prefix}_index_query")
        raw_key = linear(value, w("indexer.k_proj.weight"), name=f"{prefix}_raw_key")
    index_query = F.tensors.reshape(index_query, (tokens, config.indexer_n_heads, index_dim))
    raw_key = F.tensors.reshape(raw_key, (tokens, 1, index_dim))
    def norm_rotate(x, weight_name, output_dtype, *, lanes=()):
        name = f"{prefix}_{weight_name.removesuffix('.weight')}"
        if x.type.dtype == DType.FLOAT32:
            norm_dtype = "bfloat16" if bf16_norm_boundaries else "float32"
            return F.nn.rms_norm_rope(
                x, w(weight_name), cosine, sine, epsilon=config.epsilon, weight_bias=1.0,
                rotary_dim=config.rotary_dim, norm_dtype=norm_dtype, output_dtype=output_dtype,
                input_round_dtype=norm_dtype if bf16_norm_boundaries else None,
                output_lanes=lanes, name=name)
        normalized = rms_norm(x, w(weight_name), config.epsilon, name=name, output_dtype=x.type.dtype)
        rotated = F.nn.rope(normalized, cosine, sine, rotary_dim=config.rotary_dim)
        result = rotated if rotated.type.dtype == output_dtype else F.tensors.cast(rotated, output_dtype)
        return F.tensors.pack(result, lanes[0], axis=-1) if lanes else result

    layout = ("seq", "head", "dim")
    index_cache = F.nn.update_paged_attention_kv_cache(
        F.tensors.pack(raw_key, 8, axis=-1), index_cache, layer_id, advance, cache_kind="key", layout=layout)
    indices = F.nn.qsa_indexer(
        norm_rotate(index_query, "indexer.q_layernorm.weight", DType.BFLOAT16),
        index_cache, layer_id, as_bf16(w("indexer.k_layernorm.weight")),
        compress_ratio=config.indexer_compress_ratio, token_budget=config.indexer_budget,
        rotary_dim=config.rotary_dim, theta=config.rope_theta, epsilon=config.epsilon,
        **({"query_block": qsa_query_block} if qsa_query_block != 1 else {}), name=f"{prefix}_qsa_indices")

    query = norm_rotate(query, "q_norm.weight", value.type.dtype, lanes=(8,))
    key_dtype = DType.BFLOAT16 if cache_dtype == DType.UINT8 else cache_dtype
    key = norm_rotate(key, "k_norm.weight", key_dtype, lanes=(8,))
    val = F.tensors.pack(val, 8, axis=-1)
    no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
    paged = F.nn.update_paged_attention_kv_cache(key, paged, layer_id, no_advance, cache_kind="key", layout=layout)
    paged = F.nn.update_paged_attention_kv_cache(val, paged, layer_id, advance, cache_kind="value", layout=layout)
    attention_attrs = dict(scale=d**-0.5, layout=layout, hidden_size=config.query_size, name=f"{prefix}_attention")
    fixed = _fixed_tokens(value)
    if fixed is None and value.type.dtype == DType.FLOAT32:
        gated = F.nn.dsa_paged_attention_gated(query, indices, paged, layer_id, gate,
                                               prefix_topk=True, **attention_attrs)
    else:
        attended = F.nn.dsa_paged_attention(query, indices, paged, layer_id, **attention_attrs)
        gated = F.math.mul(F.tensors.unpack(attended, axis=-1), F.math.sigmoid(gate))
    output = linear(F.tensors.reshape(gated, (tokens, config.query_size)), w("o_proj.weight"),
                    name=f"{prefix}_attention_output")
    return output, paged, index_cache
