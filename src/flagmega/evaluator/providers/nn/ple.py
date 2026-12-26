# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate token-sideband gating, convolution, and state slicing."""

from __future__ import annotations

from dataclasses import replace

from flagmega.abi.states.ple import PleState
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.tensor_helpers import reference_torch


def evaluate_ple_gate(cls, node, arguments, context):
    value = arguments[0]
    wide = value.float()
    root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
    return root.to(value.dtype).sigmoid()


def evaluate_ple_short_conv(cls, node, arguments, context):
    torch = context.torch
    value, history, weight, *residuals = arguments
    window = torch.cat((history, value), dim=0)
    dilation = node.attrs["dilation"]
    if value.shape[0] == 1 and weight.ndim == 3:
        tapped = window[::dilation].float().T
        weighted = (tapped * weight[:, 0].float()).sum(dim=-1)[None].to(value.dtype)
    else:
        tap_weights = weight if weight.ndim == 2 else weight[:, 0].T
        taps = tap_weights.shape[0]
        weighted = torch.zeros_like(value, dtype=torch.float32)
        for tap, coeff in enumerate(tap_weights):
            start = history.shape[0] - (taps - 1 - tap) * dilation
            weighted = torch.addcmul(weighted, window[start:start + value.shape[0]].float(), coeff.float())
        weighted = weighted.to(value.dtype)
    activated = torch.nn.functional.silu(weighted)
    for residual in residuals:
        activated = residual + activated
    return activated, window[-history.shape[0]:].contiguous()


def evaluate_ple_grouped_gate(cls, node, arguments, context):
    key, query, key_scale, query_scale = arguments
    query = query.float()
    key = key * (key.square().mean(dim=-1, keepdim=True) + node.attrs["key_epsilon"]).rsqrt()
    query = query * (query.square().mean(dim=-1, keepdim=True) + node.attrs["query_epsilon"]).rsqrt()
    dot = ((key * key_scale) * (query * query_scale)).sum(dim=-1) * node.attrs["dot_scale"]
    return (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()


def evaluate_ple_gated_norm(cls, node, arguments, context):
    gate, value, conv_scale = arguments
    gated = gate.unsqueeze(-1) * value.unsqueeze(1)
    norm = gated * (gated.square().mean(dim=-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    return gated.flatten(1), (norm * conv_scale).flatten(1)


def evaluate_ple_gated_short_conv(cls, node, arguments, context):
    value, history, weight, gate, scale, residual = arguments
    gated, normalized = evaluate_ple_gated_norm(cls, node, (gate, value, scale), context)
    result, updated = evaluate_ple_short_conv(
        cls, node, (normalized, history, weight, gated, residual.float()), context,
    )
    if node.attrs.get("output_dtype") == "bfloat16":
        result = result.bfloat16()
    return result, updated


def evaluate_ple_convolution(cls, node, arguments, context):
    return ple_convolution(
        normalized=cls.normalized.read(arguments),
        state=cls.state.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        conv_kernel_size=int(node.attrs["conv_kernel_size"]),
        dilation=int(node.attrs.get("dilation", 1)),
        torch=context.torch,
    )


def ple_convolution(
    *,
    normalized,
    state,
    conv_weight,
    conv_kernel_size: int,
    dilation: int = 1,
    torch=None,
):
    torch = torch or reference_torch("PLE convolution evaluation requires PyTorch.")
    if not isinstance(state, PleState):
        raise EvaluationError(f"PLE state must be PleState, got {type(state).__name__}.")
    channels = int(normalized.shape[-1])
    if state.config.channels != channels or state.config.history != (conv_kernel_size - 1) * dilation:
        raise EvaluationError("PLE convolution state configuration does not match the operation.")
    history_state = state.history_layer(0)
    weight = conv_weight.reshape(channels, conv_kernel_size).float()
    outputs = []
    for token in range(normalized.shape[0]):
        current = normalized[token].float()
        window = torch.cat((history_state, current[None, :]), dim=0)
        history_state = window[1:]
        value = torch.zeros(channels, device=normalized.device, dtype=torch.float32)
        for k in range(conv_kernel_size):
            row = window[-1 - (conv_kernel_size - 1 - k) * dilation]
            value = torch.addcmul(value, row, weight[:, k])
        activated = torch.nn.functional.silu(value)
        outputs.append(activated.to(dtype=normalized.dtype))
    state.update_history_layer(history_state, 0)
    return torch.stack(outputs), state


def evaluate_ple_state_slice(cls, node, arguments, context):
    state = cls.state.read(arguments)
    if not isinstance(state, PleState):
        raise EvaluationError("PleStateSlice requires PleState backing.")
    layer_id = int(cls.layer_id.read(arguments).item())
    state._validate_layer(layer_id)
    return PleState(state.history[layer_id:layer_id + 1],
                    replace(state.config, num_layers=1))
