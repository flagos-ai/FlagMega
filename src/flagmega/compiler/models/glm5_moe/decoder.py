# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash decoder construction: nope MLA, noaux_tc routing, clamped SwiGLU MoE."""

from flagmega.compiler.core.importer.blocks.attention import scalar_storage, vectorize_storage
from flagmega.compiler.core.importer.blocks.ffn import (
    dense_gate_up,
    encoded_weight,
    expert_mlp,
    scaled_gate_up,
    scaled_projection,
)
from flagmega.compiler.core.importer.blocks.norm import wide_rms_norm
from flagmega.ir import F, tensor_type


def linear(value, weight, *, weight_scale=None, config=None, name=None, output_dtype=None):
    if weight_scale is None:
        return F.math.matmul(value, weight, transpose_b=True, output_data_type=output_dtype, name=name)
    if config is None:
        raise ValueError("GLM block-scaled projection requires its weight-block configuration.")
    result = scaled_projection(
        value, weight, weight_scale,
        weight_block_n=config.weight_block_n, weight_block_k=config.weight_block_k, name=name)
    if output_dtype is not None and str(output_dtype) != str(result.type.dtype.value):
        result = F.tensors.cast(result, output_dtype, name=f"{name}_cast")
    return result


def projection(value, weights, key, config, *, prefix, output_dtype=None):
    weight = weights[key]
    scale = weights.get(key + "_scale_inv")
    return linear(value, weight, weight_scale=scale, config=config,
                  output_dtype=output_dtype, name=f"{prefix}_{key.replace('.', '_')}_apply")


def rms_norm(value, weight, epsilon, *, name, output_dtype="bfloat16"):
    return wide_rms_norm(value, weight, epsilon, name=name, output_dtype=output_dtype, add_one=False)


def build_hyper_connection(streams, weights, config, *, stage, prefix):
    """Project the stream coefficients and apply the Sinkhorn normalization."""
    rows, count, width = (dim.fixed_value for dim in streams.type.shape)
    total = count * width
    name = f"{prefix}_{stage}"
    wide = F.tensors.cast(streams, "float32")
    flat = F.tensors.reshape(wide, (rows, total))
    unit = F.builtin.splat_const(tensor_type("float32", (total,)), 1.0)
    normalized = F.nn.rms_norm(flat, unit, epsilon=config.epsilon, weight_bias=0)
    projection = F.tensors.cast(weights[f"hc_{stage}_fn"], "float32")
    mixed = F.math.matmul(normalized, projection, transpose_b=True)
    base = F.tensors.cast(weights[f"hc_{stage}_base"], "float32")
    scale = F.tensors.cast(weights[f"hc_{stage}_scale"], "float32")

    def coefficients(index, start, end):
        matrix = F.tensors.slice(mixed, starts=(start,), ends=(end,), axes=(-1,))
        bias = F.tensors.slice(base, starts=(start,), ends=(end,), axes=(-1,))
        factor = F.tensors.slice(scale, starts=(index,), ends=(index + 1,), axes=(-1,))
        shape = (rows, end - start)
        factor = F.tensors.broadcast_to(F.tensors.reshape(factor, (1, 1)), shape=shape)
        bias = F.tensors.broadcast_to(F.tensors.reshape(bias, (1, end - start)), shape=shape)
        return F.math.add(F.math.mul(matrix, factor), bias)

    eps2 = F.builtin.splat_const(tensor_type("float32", (rows, count)), config.hc_eps)
    eps3 = F.builtin.splat_const(tensor_type("float32", (rows, count, count)), config.hc_eps)
    pre = F.math.add(F.math.sigmoid(coefficients(0, 0, count)), eps2)
    post = F.math.scale(F.math.sigmoid(coefficients(1, count, 2 * count)), scale=2, name=f"{name}_post")
    comb = F.tensors.reshape(coefficients(2, 2 * count, count * (count + 2)), (rows, count, count))

    def normalize(matrix, axis):
        sums = F.math.reduce_sum(matrix, axes=(axis,), keep_dims=True)
        eps = F.builtin.splat_const(sums.type, config.hc_eps)
        return F.math.div(matrix, F.tensors.broadcast_to(F.math.add(sums, eps), shape=matrix.type.shape))

    comb = normalize(F.math.add(F.nn.softmax(comb), eps3), -2)
    for _ in range(config.hc_sinkhorn_iters - 1):
        comb = normalize(normalize(comb, -1), -2)
    pre = F.tensors.broadcast_to(F.tensors.reshape(pre, (rows, count, 1)), shape=wide.type.shape)
    collapsed = F.math.reduce_sum(F.math.mul(pre, wide), axes=(1,), keep_dims=False)
    return post, comb, F.tensors.cast(collapsed, streams.type.dtype, name=f"{name}_collapsed")


def apply_hyper_connection(value, residual, post, comb, config, *, stage, prefix):
    """Expand a block result and add the doubly stochastic residual mix."""
    rows, count, width = (dim.fixed_value for dim in residual.type.shape)
    wide = F.tensors.cast(residual, "float32")
    expanded = F.tensors.reshape(F.tensors.cast(value, "float32"), (rows, 1, width))
    post = F.tensors.broadcast_to(F.tensors.reshape(post, (rows, count, 1)), shape=wide.type.shape)
    injected = F.math.mul(post, F.tensors.broadcast_to(expanded, shape=wide.type.shape))
    sources = F.tensors.reshape(wide, (rows, count, 1, width))
    coefficients = F.tensors.reshape(comb, (rows, count, count, 1))
    shape = (rows, count, count, width)
    sources = F.tensors.broadcast_to(sources, shape=shape)
    coefficients = F.tensors.broadcast_to(coefficients, shape=shape)
    mixed = F.math.reduce_sum(F.math.mul(sources, coefficients), axes=(1,), keep_dims=False)
    return F.tensors.cast(F.math.add(mixed, injected), residual.type.dtype, name=f"{prefix}_{stage}_output")


def build_mla_attention(value, state, layer_id, advance, weights, config, *, prefix,
                        dsa_state=None, dsa_layer_id=None, dsa_advance=None, topk=None,
                        indexer_kind=None, dsa_layer_ids=()):
    """Unabsorbed nope MLA over the paged KV cache.

    The compressed latent is expanded per head through ``kv_b_proj`` before the
    cache write, so the standard paged attention serves as-is; with
    ``qk_rope_head_dim == 0`` there is no rotary stage at all.
    """
    def w(name):
        return weights[f"self_attn.{name}"]
    c = config
    tokens = value.type.shape[0].fixed_value
    heads = c.num_attention_heads

    q_resid = projection(value, weights, "self_attn.q_a_proj.weight", c, prefix=prefix)
    q_resid = rms_norm(q_resid, w("q_a_layernorm.weight"), c.epsilon, name=f"{prefix}_q_a_norm")
    query = projection(q_resid, weights, "self_attn.q_b_proj.weight", c, prefix=prefix)
    query = F.tensors.reshape(query, (tokens, heads, c.qk_nope_head_dim), name=f"{prefix}_query_heads")

    compressed = projection(value, weights, "self_attn.kv_a_proj_with_mqa.weight", c, prefix=prefix)
    compressed = rms_norm(compressed, w("kv_a_layernorm.weight"), c.epsilon, name=f"{prefix}_kv_a_norm")
    layout = ("seq", "head", "dim")
    packed_q = vectorize_storage(query, 8, axis=-1)
    if "self_attn.kv_b_proj.weight" in weights:
        # Native FP8 checkpoints keep one interleaved [K,V] projection. Do
        # the exact row regrouping on the result, after the single scaled GEMM;
        # slicing the FP8 weight would require slicing its block-scale grid.
        kv = projection(compressed, weights, "self_attn.kv_b_proj.weight", c, prefix=prefix)
        span = c.qk_nope_head_dim + c.v_head_dim
        kv = F.tensors.reshape(kv, (tokens, heads, span), name=f"{prefix}_kv_heads")
        key = F.tensors.slice(kv, starts=(0,), ends=(c.qk_nope_head_dim,), axes=(-1,))
        val = F.tensors.slice(kv, starts=(c.qk_nope_head_dim,), ends=(span,), axes=(-1,))
    else:
        # BF16 checkpoints are regrouped in the constant island and passed as
        # two ordinary projections to keep the legacy path compact.
        key = F.tensors.reshape(linear(compressed, w("k_b_proj"), name=f"{prefix}_k_b"),
                                (tokens, heads, c.qk_nope_head_dim), name=f"{prefix}_key_heads")
        val = F.tensors.reshape(linear(compressed, w("v_b_proj"), name=f"{prefix}_v_b"),
                                (tokens, heads, c.v_head_dim), name=f"{prefix}_value_heads")
    packed_k, packed_v = (vectorize_storage(item, 8) for item in (key, val))
    no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
    state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance,
                                                 cache_kind="key", layout=layout)
    state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance,
                                                 cache_kind="value", layout=layout)
    output_topk = topk
    updated_dsa = dsa_state
    if c.indexer_types and indexer_kind == "full":
        indexer_q = F.math.matmul(
            q_resid, w("indexer.wq_b.weight"), transpose_b=True,
            name=f"{prefix}_dsa_indexer_q")
        indexer_key = F.math.matmul(
            value, w("indexer.wk.weight"), transpose_b=True,
            name=f"{prefix}_dsa_indexer_key")
        indexer_gate = F.math.matmul(
            value, w("indexer.index_kpool_compress_gate"), transpose_b=True,
            name=f"{prefix}_dsa_indexer_gate")
        indexer_weights = F.math.matmul(
            value, w("indexer.weights_proj.weight"), transpose_b=True,
            name=f"{prefix}_dsa_indexer_weights")
        index_layer = layer_id if dsa_layer_id is None else dsa_layer_id
        key = F.nn.layer_norm(indexer_key, w("indexer.k_norm.weight"), w("indexer.k_norm.bias"),
                              axis=-1, epsilon=c.epsilon)
        validity = F.builtin.splat_const(tensor_type(key.type.dtype, (tokens, 1)), 1.0)
        slots = F.tensors.concat(key, indexer_gate, validity, axis=-1)
        slots = F.tensors.reshape(slots, (tokens, 1, 2 * c.index_head_dim + 1))
        updated_dsa = F.nn.update_paged_attention_kv_cache(
            slots, dsa_state, index_layer, dsa_advance, cache_kind="index", layout=layout,
        )
        indexer_q = F.tensors.reshape(indexer_q, (tokens, c.index_n_heads, c.index_head_dim))
        output_topk = F.nn.sparse_index_select(
            indexer_q, updated_dsa, index_layer, indexer_weights,
            w("indexer.index_kpool_compress_ape"), dsa_advance,
            topk=c.index_topk, pool_size=c.index_kpool, tail=c.index_kpool_always_select_tail,
            name=f"{prefix}_sparse_indices",
        )
    indices = () if output_topk is None else (output_topk,)
    attended = F.nn.paged_attention(
        packed_q, state, layer_id, *indices, scale=c.qk_nope_head_dim ** -0.5,
        layout=layout, hidden_size=c.query_size, name=f"{prefix}_attention",
    )
    context = F.tensors.reshape(scalar_storage(attended, axis=-1), (tokens, c.query_size),
                                name=f"{prefix}_attention_context")
    output = projection(context, weights, "self_attn.o_proj.weight", c, prefix=prefix)
    return output, state, updated_dsa, output_topk


def build_kda_attention(value, conv_state, recurrent_state, weights, config, *, prefix):
    """GLM-5.3 KDA decode step per the published modeling.

    Mixed q/k/v through the depthwise short convolution (with SiLU), then one
    KDA recurrent step with the per-channel log-decay ``lower_bound *
    sigmoid(exp(A_log)·(g + dt_bias))`` from the published forget gate, a
    per-head sigmoid write strength, L2-normalized q/k, and a gated RMSNorm on
    the output before the out projection.
    """
    def w(name):
        return weights[f"self_attn.{name}"]
    c = config
    tokens = value.type.shape[0].fixed_value
    heads = c.kda_num_heads
    dim = c.kda_head_dim

    parts = tuple(projection(value, weights, f"self_attn.{role}_proj.weight", c, prefix=prefix)
                  for role in ("q", "k", "v"))
    qkv = F.tensors.concat(*parts, axis=-1)
    channels = 3 * heads * dim
    kernel = c.kda_conv_kernel_size
    history = F.tensors.reshape(conv_state, (channels, kernel - 1))
    weight = F.tensors.reshape(w("conv1d.weight"), (channels, 1, kernel))
    convolution = F.nn.gated_delta_net_convolution(
        qkv, history, weight, conv_kernel_size=kernel, round_products=False,
        round_before_activation=False, accumulation_order="chronological", name=f"{prefix}_conv",
    )
    convolved, history = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    conv_state_out = F.tensors.reshape(history, conv_state.type.shape)
    beta = projection(value, weights, "self_attn.b_proj.weight", c, prefix=prefix)
    forget = projection(value, weights, "self_attn.f_a_proj.weight", c, prefix=prefix)
    output_gate = projection(value, weights, "self_attn.g_a_proj.weight", c, prefix=prefix)
    output_gate = projection(output_gate, weights, "self_attn.g_b_proj.weight", c, prefix=prefix)
    recurrent = F.nn.gated_delta_net(
        recurrent_state, convolved, output_gate, forget, beta, w("f_b_proj.weight"),
        w("decay_rate_map"), w("dt_bias_map"), w("o_norm.weight"), variant="kda",
        lower_bound=c.kda_gate_lower_bound, num_key_heads=heads, num_value_heads=heads,
        key_head_dim=dim, value_head_dim=dim, qk_norm_epsilon=1e-6, epsilon=c.epsilon,
        name=f"{prefix}_recurrent",
    )
    gated, recurrent_state_out = F.tensors.get_items(recurrent, 0, 1, name_prefix=f"{prefix}_recurrent")
    output = projection(F.tensors.reshape(gated, (tokens, heads * dim), name=f"{prefix}_out_flat"),
                        weights, "self_attn.o_proj.weight", c, prefix=prefix)
    return output, conv_state_out, recurrent_state_out


def sigmoid_noaux_tc_routing(value, weights, config, *, prefix):
    """Rank correction-biased scores and retain the unbiased sigmoid weights."""
    logits = linear(value, weights["mlp.gate.weight"], output_dtype="float32", name=f"{prefix}_router_logits")
    bias = F.tensors.cast(weights["mlp.gate.e_score_correction_bias"], "float32")
    route = F.nn.moe_route(
        logits, bias, topk=config.num_experts_per_tok, score_fn="sigmoid",
        weight_scale=config.routed_scaling_factor, name=f"{prefix}_router",
    )
    ids, scores = F.tensors.get_items(route, 0, 1, name_prefix=f"{prefix}_router")
    return scores, ids


def build_moe(value, weights, config, *, prefix):
    scores, ids = sigmoid_noaux_tc_routing(value, weights, config, prefix=prefix)

    def bank(part):
        key = f"mlp.experts.{part}_proj"
        return encoded_weight(
            weights[key], dtype=value.type.dtype, scales=weights.get(key + "_scale_inv"),
            block_n=config.weight_block_n, block_k=config.weight_block_k,
        )

    routed = expert_mlp(
        value, ids, scores, *(bank(part) for part in ("gate", "up", "down")),
        activation_limit=config.swiglu_limit, name=f"{prefix}_routed_experts",
    )
    shared_weights = {
        key.replace("mlp.shared_experts.", "mlp."): operand
        for key, operand in weights.items() if key.startswith("mlp.shared_experts.")
    }
    shared = build_dense_mlp(value, shared_weights, config, prefix=f"{prefix}_shared")
    return F.math.add(routed, shared, name=f"{prefix}_moe_output")


def build_dense_mlp(value, weights, config, *, prefix):
    """GLM dense SwiGLU block used by the first ``first_k_dense_replace`` layers."""

    gate_scale = weights.get("mlp.gate_proj.weight_scale_inv")
    up_scale = weights.get("mlp.up_proj.weight_scale_inv")
    if gate_scale is None and up_scale is None:
        gate_up = dense_gate_up(
            value,
            weights["mlp.gate_proj.weight"],
            weights["mlp.up_proj.weight"],
            gate_clamp_max=config.swiglu_limit,
            up_clamp=config.swiglu_limit,
            name=f"{prefix}_dense_mlp_gate_up",
        )
    else:
        if gate_scale is None or up_scale is None:
            raise ValueError("GLM dense FP8 gate/up projections must provide both scale tensors.")
        gate_up = scaled_gate_up(
            value, weights["mlp.gate_proj.weight"], weights["mlp.up_proj.weight"], gate_scale, up_scale,
            activation="silu", weight_block_n=config.weight_block_n, weight_block_k=config.weight_block_k,
            gate_clamp_max=config.swiglu_limit, up_clamp=config.swiglu_limit,
            name=f"{prefix}_dense_mlp_gate_up_fp8")
    return linear(gate_up, weights["mlp.down_proj.weight"],
                  weight_scale=weights.get("mlp.down_proj.weight_scale_inv"), config=config,
                  name=f"{prefix}_dense_mlp_down")
