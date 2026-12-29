# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Editable decoder construction; no model-specific behavior in codegen."""

from flagmega.compiler.core.importer.blocks.attention import apply_rotary, scalar_storage, vectorize_storage
from flagmega.compiler.core.importer.blocks.ffn import expert_mlp, scaled_projection, top_k_routes
from flagmega.compiler.core.importer.blocks.norm import wide_rms_norm as rms_norm
from flagmega.compiler.core.importer.blocks.recurrent import gated_delta_net
from flagmega.ir import DType, F, tensor_type
from flagmega.ir.formats.quantized import block_elements


def linear(value, weight, *, name=None, output_dtype=None):
    return F.math.matmul(value, weight, transpose_b=True, output_data_type=output_dtype, name=name)


def gdn_output_projection(value, weight, *, name):
    if weight.type.dtype != DType.UINT8:
        return linear(value, weight, name=name)
    # Q8_0 owns one little-endian fp16 scale and 32 signed codes per block.
    # Bind the source bytes in the recurrent output's tiled head order.
    block_k = block_elements("Q8_0")
    n, k = weight.type.shape[0].fixed_value, value.type.shape[1].fixed_value
    scale = F.builtin.splat_const(tensor_type("float32", (n, k // block_k)), 1.0)
    return scaled_projection(value, weight, scale, weight_block_n=1, weight_block_k=block_k,
                                      weight_encoding="Q8_0", name=name)


def build_linear_attention(value, state, layer_id, weights, config, *, prefix, value_head_order="grouped"):
    def w(name):
        return weights[f"linear_attn.{name}"]
    layer_state = F.nn.gated_delta_net_state_slice(state, layer_id, name=f"{prefix}_state_view")
    qkv = linear(value, w("in_proj_qkv.weight"), name=f"{prefix}_qkv")
    z = linear(value, w("in_proj_z.weight"), name=f"{prefix}_z")
    convolution = F.nn.gated_delta_net_convolution(qkv, layer_state, w("conv1d.weight"),
                                                   conv_kernel_size=config.conv_kernel_size,
                                                   name=f"{prefix}_convolution")
    convolved, updated = F.tensors.get_items(convolution, 0, 1, name_prefix=f"{prefix}_conv")
    recurrent = gated_delta_net(updated, convolved, z, value, w("in_proj_b.weight"),
                                                    w("in_proj_a.weight"), w("A_log"), w("dt_bias"), w("norm.weight"),
                                                    num_key_heads=config.num_key_heads,
                                                    num_value_heads=config.num_value_heads,
                                                    key_head_dim=config.key_head_dim,
                                                    value_head_dim=config.value_head_dim, epsilon=config.epsilon,
                                                    value_head_order=value_head_order,
                                                    name=f"{prefix}_recurrent")
    output = F.tensors.get_item(recurrent, 0)
    return gdn_output_projection(output, w("out_proj.weight"), name=f"{prefix}_attention_output")


def partial_rope(value, cosine, sine, config, *, name):
    return apply_rotary(value, cosine, sine, rotary_dim=config.rotary_dim, name=name)


def build_full_attention(value, state, layer_id, advance, cosine, sine, weights, config, *, prefix,
                         fused_projection=False):
    def w(name):
        return weights[f"self_attn.{name}"]
    c = config
    tokens = value.type.shape[0]
    heads = c.num_attention_heads
    dim = c.head_dim
    if fused_projection:
        # ``qkvg.weight`` arrives already regrouped by main's constant island:
        # the checkpoint's per-head [query, gate] rows are contiguous blocks
        # and k/v are appended, so ONE projection serves q/k/v/gate; the
        # downstream slices become plain contiguous ranges and the two
        # separate k/v GEMV phases disappear.  Row permutation and
        # concatenation are exact weight-layout transforms: every output row
        # is still the same dot product, so numerics are unchanged.
        projected = linear(value, w("qkvg.weight"), name=f"{prefix}_qkvg")
        query = F.tensors.slice(projected, starts=(0, ), ends=(heads * dim, ), axes=(-1, ),
                                name=f"{prefix}_query_slice")
        gate = F.tensors.slice(projected, starts=(heads * dim + 2 * c.num_key_value_heads * dim, ),
                               ends=(None, ), axes=(-1, ), name=f"{prefix}_gate_slice")
        key = F.tensors.slice(projected, starts=(heads * dim, ),
                              ends=(heads * dim + c.num_key_value_heads * dim, ), axes=(-1, ),
                              name=f"{prefix}_key_slice")
        val = F.tensors.slice(projected, starts=(heads * dim + c.num_key_value_heads * dim, ),
                              ends=(heads * dim + 2 * c.num_key_value_heads * dim, ), axes=(-1, ),
                              name=f"{prefix}_value_slice")
        query = F.tensors.reshape(query, (tokens, heads, dim))
        gate = F.tensors.reshape(gate, (tokens, heads, dim))
        key = F.tensors.reshape(key, (tokens, c.num_key_value_heads, dim))
        val = F.tensors.reshape(val, (tokens, c.num_key_value_heads, dim))
    else:
        query, key, val = (
            linear(value, w(f"{part}_proj.weight"), name=f"{prefix}_{part}_flat") for part in ("q", "k", "v")
        )
        query = F.tensors.reshape(query, (tokens, heads, dim))
        key = F.tensors.reshape(key, (tokens, c.num_key_value_heads, dim))
        val = F.tensors.reshape(val, (tokens, c.num_key_value_heads, dim))
        gate = F.tensors.reshape(linear(value, w("gate_proj.weight"), name=f"{prefix}_gate"),
                                 (tokens, heads, dim))
    query = rms_norm(query, w("q_norm.weight"), c.epsilon, name=f"{prefix}_q_norm")
    key = rms_norm(key, w("k_norm.weight"), c.epsilon, name=f"{prefix}_k_norm")
    query = partial_rope(query, cosine, sine, c, name=f"{prefix}_q_rope")
    key = partial_rope(key, cosine, sine, c, name=f"{prefix}_k_rope")
    packed_q, packed_k, packed_v = (vectorize_storage(item, 8, axis=-1) for item in (query, key, val))
    no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
    layout = ("seq", "head", "dim")
    state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind="key", layout=layout)
    state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind="value", layout=layout)
    attended = F.nn.paged_attention(packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout,
                                    hidden_size=c.query_size)
    scalar = scalar_storage(attended, axis=-1)
    gated = F.math.mul(scalar, F.math.sigmoid(gate, name=f"{prefix}_attention_gate"))
    output = linear(F.tensors.reshape(gated, (tokens, c.query_size)), w("o_proj.weight"),
                    name=f"{prefix}_attention_output")
    return output, state


def build_moe(value, weights, config, *, prefix, build_shared_expert=None, router_output_dtype="float32"):
    c = config
    router_logits = linear(
        value, weights["mlp.gate.weight"], output_dtype=router_output_dtype, name=f"{prefix}_router_logits"
    )
    if router_output_dtype != "float32":
        router_logits = F.tensors.cast(router_logits, "float32")
    scores, ids = top_k_routes(router_logits, c.num_experts_per_tok, prefix=f"{prefix}_router")
    routed = expert_mlp(
        value, ids, scores, *(weights[f"mlp.experts.{part}_proj"] for part in ("gate", "up", "down")),
        name=f"{prefix}_routed_experts",
    )
    shared_gate = F.math.sigmoid(linear(value, weights["mlp.shared_expert_gate.weight"]), name=f"{prefix}_shared_gate")
    if build_shared_expert is not None:
        shared = build_shared_expert(value, weights, shared_gate, prefix=prefix)
        return F.math.add(routed, shared, name=f"{prefix}_moe_output")
    gate = linear(value, weights["mlp.shared_expert.gate_proj.weight"])
    up = linear(value, weights["mlp.shared_expert.up_proj.weight"])
    down = linear(F.math.mul(F.math.silu(gate), up), weights["mlp.shared_expert.down_proj.weight"])
    coefficient = F.tensors.broadcast_to(shared_gate, shape=down.type.shape)
    shared = F.math.mul(down, coefficient, name=f"{prefix}_shared_experts")
    return F.math.add(routed, shared, name=f"{prefix}_moe_output")
