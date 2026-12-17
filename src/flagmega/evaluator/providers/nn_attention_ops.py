# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for attention operators."""

from __future__ import annotations

from math import prod

from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops.nn.attention._head_window import head_window_view
from flagmega.ir.ops.nn.attention.dsa_paged_attention import DsaPagedAttention
from flagmega.ir.ops.nn.attention.rope import RoPE
from flagmega.ir.ops.nn.norm._norm import repack_default_vector, scalar_dtype, unpack_default_vector


def evaluate_dsa_paged_attention_gated(cls, node, arguments, context):
    attention = DsaPagedAttention.infer_type(
        tuple(context.module.node_map[value] for value in node.inputs[:4]), node.attrs)
    attended = DsaPagedAttention.evaluate(node, arguments[:4], context)
    gate = unpack_default_vector(arguments[4], tensor_of(context.module.node_map[node.inputs[4]].type))
    gate = head_window_view(gate, node.attrs.get("gate_window"))
    output = unpack_default_vector(attended, tensor_of(attention)).float() * gate.float().sigmoid()
    return repack_default_vector(output, tensor_of(node.type))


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
    rope_dtype = getattr(context.torch, attrs.get("rope_input_dtype") or scalar_dtype(result_type.dtype).value)
    result = RoPE.apply_rotary(norm.to(rope_dtype), cos, sin, attrs.get("rotary_dim"), context.torch).to(dtype)
    return repack_default_vector(result, result_type)


def evaluate_ro_pe(cls, node, arguments, context):
    value = cls.input.read(arguments)
    return cls.apply_rotary(value, cls.cos.read(arguments), cls.sin.read(arguments),
                            node.attrs.get("rotary_dim"), context.torch)


HANDLERS = {
    "nn.dsa_paged_attention_gated": evaluate_dsa_paged_attention_gated,
    "nn.mla_projection": evaluate_mla_projection,
    "nn.rms_norm_rope": evaluate_rms_norm_ro_pe,
    "nn.rope": evaluate_ro_pe,
}
