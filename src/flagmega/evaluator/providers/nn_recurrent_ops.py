# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for recurrent operators."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from math import prod

from flagmega.errors import EvaluationError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import tensor_type
from flagmega.ir.ops.nn.recurrent.delta_rule_block_update import delta_rule_block_update, state_field_layout
from flagmega.ir.ops.nn.recurrent.delta_rule_chunk_transfer import _initial_state, chunk_fixup, chunk_transfer
from flagmega.ir.ops.nn.recurrent.delta_rule_coefficients import delta_rule_coefficients
from flagmega.ir.ops.nn.recurrent.gated_delta_net import gated_delta_net
from flagmega.ir.ops.nn.recurrent.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_input_projection import _NO_LANES
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical


def evaluate_delta_rule_block_update(cls, node, arguments, context):
    query, key, value, coefficients, log_prefix, state = (parameter.read(arguments)
                                                          for parameter in cls.input_parameters)
    state_type = context.types[cls.state.read(node.inputs)]
    field_type = dict(state_type.fields)[node.attrs["state_field"]]
    spec = state_field_layout(field_type, node.attrs, tensor_of(context.types[cls.value.read(node.inputs)]),
                              tensor_of(context.types[cls.key.read(node.inputs)]))
    field = node.attrs["state_field"]
    try:
        storage = state[field] if isinstance(state, Mapping) else getattr(state, field)
    except (KeyError, AttributeError) as error:
        raise EvaluationError(f"DeltaRuleBlockUpdate state has no field {field!r}.") from error
    unpacked = unpack_physical(storage, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else storage
    order = tuple(spec.axes.index(axis) for axis in ("head", "value", "key"))
    if "layer" in spec.axes:
        order = (spec.axes.index("layer"), *order)
    initial = unpacked.permute(order).reshape(value.shape[1], value.shape[2], key.shape[2])
    output, final = delta_rule_block_update(query, key, value, coefficients, log_prefix, initial,
                                            scale=node.attrs["scale"], torch=context.torch)
    canonical_axes = ("head", "value", "key")
    if "layer" in spec.axes:
        final = final.unsqueeze(0)
        canonical_axes = ("layer", *canonical_axes)
    final = final.permute(tuple(canonical_axes.index(axis) for axis in spec.axes)).contiguous()
    packed = pack_physical(final, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else final
    storage.copy_(packed)
    return output, state


def evaluate_delta_rule_chunk_transfer(cls, node, arguments, context):
    return chunk_transfer(*arguments, chunk_size=node.attrs["chunk_size"],
                          matrix_kind=node.attrs["matrix_kind"], torch=context.torch)


def evaluate_delta_rule_chunk_fixup(cls, node, arguments, context):
    m, n, state = arguments
    logical = tensor_of(context.types[node.inputs[1]])
    tensor = tensor_type("bfloat16", (1, logical.shape[1], 128))
    initial, _, _ = _initial_state(state, context.types[node.inputs[2]], node.attrs, tensor, tensor)
    return chunk_fixup(m, n, initial, torch=context.torch)


def evaluate_delta_rule_chunked_block_update(cls, node, arguments, context):
    q, k, v, c, p, state, fixed = arguments
    value_type, key_type = (tensor_of(context.types[node.inputs[i]]) for i in (2, 1))
    initial, storage, spec = _initial_state(state, context.types[node.inputs[5]], node.attrs, value_type, key_type)
    outputs = []
    size = node.attrs["chunk_size"]
    for chunk, begin in enumerate(range(0, len(q), size)):
        end = min(begin + size, len(q))
        output, final = delta_rule_block_update(q[begin:end], k[begin:end], v[begin:end],
                                                c[begin // 64:(end + 63) // 64], p[begin // 64:(end + 63) // 64],
                                                initial if chunk == 0 else fixed[chunk - 1],
                                                scale=node.attrs["scale"], torch=context.torch)
        outputs.append(output)
    axes = ("head", "value", "key")
    if "layer" in spec.axes:
        final, axes = final.unsqueeze(0), ("layer", *axes)
    final = final.permute(tuple(axes.index(a) for a in spec.axes)).contiguous()
    storage.copy_(pack_physical(final, len(spec.axes), spec.lanes, spec.vector_axes) if spec.lanes else final)
    return context.torch.cat(outputs), state


def evaluate_delta_rule_coefficients(cls, node, arguments, context):
    return delta_rule_coefficients(cls.key.read(arguments), cls.beta.read(arguments), node.attrs["block_size"],
                                   torch=context.torch)


def evaluate_gated_delta_net(cls, node, arguments, context):
    return gated_delta_net(
        hidden=cls.value.read(arguments),
        state=cls.state.read(arguments),
        qkv_weight=cls.qkv_weight.read(arguments),
        qkv_scale=cls.qkv_scale.read(arguments),
        z_weight=cls.z_weight.read(arguments),
        z_scale=cls.z_scale.read(arguments),
        b_weight=cls.b_weight.read(arguments),
        a_weight=cls.a_weight.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        a_log=cls.a_log.read(arguments),
        dt_bias=cls.dt_bias.read(arguments),
        norm_weight=cls.norm_weight.read(arguments),
        output_weight=cls.output_weight.read(arguments),
        output_scale=cls.output_scale.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
    )


def evaluate_kda_convolution(cls, node, arguments, context):
    torch = context.torch
    # [3, heads, head_dim]: the published part order is q, k, v.
    current = torch.stack([parameter.read(arguments).float().squeeze(0)
                           for parameter in (cls.query, cls.key, cls.value)])
    state = cls.conv_state.read(arguments).float()                 # [3, heads, head_dim, kernel-1]
    weight = cls.conv_weight.read(arguments).float()               # [3, heads, head_dim, kernel]
    kernel = int(node.attrs["kernel_size"])
    convolved = torch.nn.functional.silu(
        (state * weight[..., : kernel - 1]).sum(dim=-1) + weight[..., kernel - 1] * current
    ).to(torch.bfloat16)
    shifted = torch.cat([state[..., 1:], current.unsqueeze(-1)], dim=-1).to(torch.bfloat16)
    return (*(convolved[part].unsqueeze(0) for part in range(3)), shifted)


def evaluate_kda_recurrent_core(cls, node, arguments, context):
    q = cls.query.read(arguments).float()
    k = cls.key.read(arguments).float()
    v = cls.value.read(arguments).float()
    decay = cls.decay.read(arguments).float()
    beta = cls.beta.read(arguments).float()
    state = cls.state.read(arguments).float()
    epsilon = float(node.attrs["epsilon"])
    if node.attrs["l2norm_in_kernel"]:
        q = q / context.torch.sqrt(q.pow(2).sum(-1, keepdim=True) + epsilon)
        k = k / context.torch.sqrt(k.pow(2).sum(-1, keepdim=True) + epsilon)
    q = q * float(node.attrs.get("query_scale", 1.0))
    state = state * decay.exp().unsqueeze(-1)
    correction = (state * k.unsqueeze(-1)).sum(-2)
    value = v - correction
    value = value * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * value.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(-2)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    out = out.to(context.torch.bfloat16)
    return out.reshape(1, out.shape[1], out.shape[2] // prod(lanes), *lanes), state


def evaluate_kda_gated_recurrent_core(cls, node, arguments, context):
    if node.attrs.get("arithmetic", "recurrent") == "chunk_bf16":
        return cls._evaluate_chunk(node, arguments, context)
    q = cls.query.read(arguments).float()
    k = cls.key.read(arguments).float()
    v = cls.value.read(arguments).float()
    state = cls.state.read(arguments).float()
    epsilon = float(node.attrs["epsilon"])
    # naive_kda_lowerbound_gate: the raw projection widens first, then the
    # bias add, the exp(A_log) product and the sigmoid all stay FP32.
    gate = cls.gate.read(arguments).float() + cls.gate_bias.read(arguments).float()
    decay = float(node.attrs["lower_bound"]) * context.torch.sigmoid(
        cls._decay_rate_value(node, arguments) * gate)
    beta = context.torch.sigmoid(cls.beta_logits.read(arguments).float())
    if node.attrs["l2norm_in_kernel"]:
        q = q / context.torch.sqrt(q.pow(2).sum(-1, keepdim=True) + epsilon)
        k = k / context.torch.sqrt(k.pow(2).sum(-1, keepdim=True) + epsilon)
    q = q * float(node.attrs.get("query_scale", 1.0))
    state = state * decay.exp().unsqueeze(-1)
    correction = (state * k.unsqueeze(-1)).sum(-2)
    value = (v - correction) * beta.unsqueeze(-1)
    state = state + k.unsqueeze(-1) * value.unsqueeze(-2)
    out = (state * q.unsqueeze(-1)).sum(-2)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    out = out.to(context.torch.bfloat16)
    return out.reshape(1, out.shape[1], out.shape[2] // prod(lanes), *lanes), state


def evaluate_kda_gated_step(cls, node, arguments, context):
    prefill = bool(cls.prefill.read(arguments).item())
    static = replace(node, attrs={**node.attrs, "arithmetic": "chunk_bf16" if prefill else "recurrent"})
    return KdaGatedRecurrentCore.evaluate(static, arguments[:8], context)


def evaluate_kda_input_projection(cls, node, arguments, context):
    value = cls.value.read(arguments).reshape(1, -1).float()
    results = []
    for weight, field, lanes in zip(
        arguments[1:], node.type.fields, node.attrs.get("output_lanes", _NO_LANES), strict=True
    ):
        # The evaluator's FP32 projection keeps the sole BF16 boundary at
        # the result. Packed types reshape that already rounded result.
        result = (value @ weight.reshape(-1, value.shape[-1]).float().T).bfloat16()
        shape = tuple(dim.fixed_value for dim in tensor_of(field).shape)
        results.append(result.reshape(*shape, *lanes))
    return tuple(results)


def evaluate_ple_gate(cls, node, arguments, context):
    value = arguments[0]
    wide = value.float()
    root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
    return root.to(value.dtype).sigmoid()


def evaluate_ple_short_conv(cls, node, arguments, context):
    torch = context.torch
    value, history, weight, *residuals = arguments
    window = torch.cat((history, value), dim=0)
    tapped = window[::node.attrs["dilation"]].float().T
    weighted = (tapped * weight[:, 0].float()).sum(dim=-1).to(value.dtype)
    activated = torch.nn.functional.silu(weighted[None])
    for residual in residuals:
        activated = residual + activated
    return activated, window[1:].contiguous()


def evaluate_ple_grouped_gate(cls, node, arguments, context):
    key, query, key_scale, query_scale = arguments
    key = key * (key.square().mean(dim=-1, keepdim=True) + node.attrs["key_epsilon"]).rsqrt()
    query = query * (query.square().mean(dim=-1, keepdim=True) + node.attrs["query_epsilon"]).rsqrt()
    dot = ((key * key_scale) * (query * query_scale)).sum(dim=-1) * node.attrs["dot_scale"]
    return (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()


def evaluate_ple_gated_norm(cls, node, arguments, context):
    gate, value, conv_scale = arguments
    gated = gate.unsqueeze(-1) * value.unsqueeze(1)
    norm = gated * (gated.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    return gated.flatten(1), (norm * conv_scale).flatten(1)


HANDLERS = {
    "nn.delta_rule_block_update": evaluate_delta_rule_block_update,
    "nn.delta_rule_chunk_transfer": evaluate_delta_rule_chunk_transfer,
    "nn.delta_rule_chunk_fixup": evaluate_delta_rule_chunk_fixup,
    "nn.delta_rule_chunked_block_update": evaluate_delta_rule_chunked_block_update,
    "nn.delta_rule_coefficients": evaluate_delta_rule_coefficients,
    "nn.gated_delta_net": evaluate_gated_delta_net,
    "nn.kda_convolution": evaluate_kda_convolution,
    "nn.kda_recurrent_core": evaluate_kda_recurrent_core,
    "nn.kda_gated_recurrent_core": evaluate_kda_gated_recurrent_core,
    "nn.kda_gated_step": evaluate_kda_gated_step,
    "nn.kda_input_projection": evaluate_kda_input_projection,
    "nn.ple_gate": evaluate_ple_gate,
    "nn.ple_short_conv": evaluate_ple_short_conv,
    "nn.ple_grouped_gate": evaluate_ple_grouped_gate,
    "nn.ple_gated_norm": evaluate_ple_gated_norm,
}
