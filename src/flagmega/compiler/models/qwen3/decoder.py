# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build reusable decoder function bodies."""

from __future__ import annotations

from functools import partial

from flagmega.compiler.core.importer.blocks.attention import build_paged_attention
from flagmega.compiler.core.importer.blocks.ffn import gated_projection, linear_projection, unit_block_scale
from flagmega.compiler.core.importer.core.architecture import ArchitectureSpec
from flagmega.ir import (
    DType,
    tensor_type,
)


def build_decode_body(builder, name, encodings, storage, *, config, fixed_step, hidden_type,
                      intermediate_type, state_type, position_embeddings):
    def decode_parameter(parameter: str, value_type):
        return builder.var(
            parameter,
            value_type,
            id=f"{name}_{parameter}",
            metadata={"function_parameter": name},
        )
    decode_cos = decode_parameter("rotary_cos", position_embeddings[0].type)
    decode_sin = decode_parameter("rotary_sin", position_embeddings[1].type)

    decode_hidden = decode_parameter("hidden", hidden_type)
    decode_state = decode_parameter("state", state_type)
    decode_input_norm_weight = decode_parameter(
        "input_norm_weight", tensor_type(DType.BFLOAT16, [config.hidden_size])
    )
    decode_q_weight = decode_parameter("q_weight", storage["self_attn.q_proj.weight"])
    decode_k_weight = decode_parameter("k_weight", storage["self_attn.k_proj.weight"])
    decode_v_weight = decode_parameter("v_weight", storage["self_attn.v_proj.weight"])
    decode_q_norm_weight = decode_parameter(
        "q_norm_weight", tensor_type(DType.BFLOAT16, [config.head_dim])
    )
    decode_k_norm_weight = decode_parameter(
        "k_norm_weight", tensor_type(DType.BFLOAT16, [config.head_dim])
    )
    decode_o_weight = decode_parameter("o_weight", storage["self_attn.o_proj.weight"])
    decode_post_norm_weight = decode_parameter(
        "post_norm_weight", tensor_type(DType.BFLOAT16, [config.hidden_size])
    )
    decode_gate_weight = decode_parameter("gate_weight", storage["mlp.gate_proj.weight"])
    decode_up_weight = decode_parameter("up_weight", storage["mlp.up_proj.weight"])
    decode_down_weight = decode_parameter("down_weight", storage["mlp.down_proj.weight"])
    decode_layer_id = decode_parameter(
        "layer_id", tensor_type(DType.INT32, [])
    )
    advance_sequence = (
        decode_parameter("advance_sequence", tensor_type(DType.BOOL, ())) if fixed_step else None
    )
    decode_parameters = (
        decode_hidden,
        decode_state,
        decode_input_norm_weight,
        decode_q_weight,
        decode_k_weight,
        decode_v_weight,
        decode_q_norm_weight,
        decode_k_norm_weight,
        decode_o_weight,
        decode_post_norm_weight,
        decode_gate_weight,
        decode_up_weight,
        decode_down_weight,
        decode_layer_id,
        decode_cos,
        decode_sin,
        *(() if advance_sequence is None else (advance_sequence,)),
    )

    attention_encodings = None
    if any(encodings[name] is not None for name in (
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "self_attn.o_proj.weight")):
        attention_encodings = {
            "query": encodings["self_attn.q_proj.weight"],
            "key": encodings["self_attn.k_proj.weight"],
            "value": encodings["self_attn.v_proj.weight"],
            "output": encodings["self_attn.o_proj.weight"],
        }

    attention = partial(
        build_paged_attention,
        builder,
        prefix=name,
        q_weight=decode_q_weight,
        k_weight=decode_k_weight,
        v_weight=decode_v_weight,
        q_norm_weight=decode_q_norm_weight,
        k_norm_weight=decode_k_norm_weight,
        output_weight=decode_o_weight,
        layer_id=decode_layer_id,
        config=config,
        output_id=f"{name}_attention_output",
        updated_state_id=f"{name}_updated_state",
        position_embeddings=(decode_cos, decode_sin),
        advance_sequence=advance_sequence,
        encodings=attention_encodings,
    )


    def feed_forward(value):
        scale = None
        if encodings["mlp.gate_proj.weight"] is not None:
            scale = unit_block_scale(
                builder, config.intermediate_size, config.hidden_size, node_id=f"{name}_gate_up_scale",
            )
        projected = gated_projection(
            builder, value, decode_gate_weight, decode_up_weight, intermediate_type, name=f"{name}_mlp_gate_up",
            encoding=(encodings["mlp.gate_proj.weight"], encodings["mlp.up_proj.weight"])
            if scale is not None else None,
            scales=(scale, scale),
        )
        return linear_projection(
            builder, projected, decode_down_weight, encodings["mlp.down_proj.weight"],
            node_id=f"{name}_mlp_down", output_type=hidden_type,
        )

    architecture = ArchitectureSpec(attention=attention, feed_forward=feed_forward, epsilon=config.epsilon)
    decode_output, decode_updated_state = architecture.build_layer(
        builder, decode_hidden, decode_state, decode_input_norm_weight, decode_post_norm_weight, name=name,
    )
    return decode_parameters, [decode_output, decode_updated_state]
