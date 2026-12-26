# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate key-decay attention projections, convolution, and recurrence."""

from __future__ import annotations

from dataclasses import replace
from math import prod

from flagmega.ir.ops.nn.recurrent.kda_gated_recurrent_core import KdaGatedRecurrentCore
from flagmega.ir.ops.nn.recurrent.kda_input_projection import _NO_LANES
from flagmega.ir.types.distributed_inference import tensor_of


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
