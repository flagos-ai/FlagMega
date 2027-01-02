# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate convolution, gates, and scan steps for delta-rule recurrence."""

from __future__ import annotations

from flagmega.abi.states.gdn import GatedDeltaNetState, GatedDeltaNetUpdates
from flagmega.abi.states.ple import PleState
from flagmega.compiler.core.evaluator.providers.registry import register_evaluator, register_evaluator_helper
from flagmega.compiler.core.evaluator.providers.tensor_helpers import reference_torch
from flagmega.compiler.ops.recurrent.gated_delta_core import gated_delta_net_recurrent_core
from flagmega.errors import EvaluationError


@register_evaluator("nn.gdn_convolution")
def evaluate_gdn_convolution(cls, node, arguments, context):
    outputs = cls.state_out.read(arguments)
    return gated_delta_net_convolution(
        qkv=cls.qkv.read(arguments),
        state=cls.state.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        conv_kernel_size=int(node.attrs["conv_kernel_size"]),
        dilation=node.attrs.get("dilation", 1),
        round_products=bool(node.attrs.get("round_products", True)),
        round_before_activation=bool(node.attrs.get("round_before_activation", True)),
        accumulation_order=str(node.attrs.get("accumulation_order", "current_first")),
        torch=context.torch,
        state_out=None if node.attrs.get("token_states") else (outputs[0] if outputs else None),
        token_states=outputs if node.attrs.get("token_states") else (),
        readonly_state=node.attrs.get("readonly_state", False),
    )


@register_evaluator_helper
def gated_delta_net_convolution(
    *,
    qkv,
    state,
    conv_weight,
    conv_kernel_size: int,
    dilation: int = 1,
    round_products: bool = True,
    round_before_activation: bool = True,
    accumulation_order: str = "current_first",
    torch=None,
    state_out=None,
    token_states=(),
    readonly_state=False,
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    history_size = (conv_kernel_size - 1) * dilation
    channels = qkv.shape[-1]
    if isinstance(state, GatedDeltaNetState) and state.config.is_ragged:
        target = state if state_out is None else state_out
        outputs = [
            gated_delta_net_convolution(
                qkv=qkv[begin:end], state=state.slot_view(slot), conv_weight=conv_weight,
                conv_kernel_size=conv_kernel_size, dilation=dilation, round_products=round_products,
                round_before_activation=round_before_activation, accumulation_order=accumulation_order,
                torch=torch, state_out=target.slot_view(slot), readonly_state=readonly_state,
            )[0]
            for slot, (begin, end) in state.sequence_ranges(qkv.shape[0])
        ]
        return torch.cat(outputs), target
    if isinstance(state, GatedDeltaNetState):
        conv_state = state.convolution_layer(0)
    elif isinstance(state, PleState):
        conv_state = state.history_layer(0).transpose(0, 1)
    elif isinstance(state, torch.Tensor):
        conv_state = state
    else:
        raise EvaluationError("Convolution requires recurrent or tensor history.")
    if conv_state.shape != (channels, history_size):
        raise EvaluationError("Convolution history shape does not match the operation.")
    weight = conv_weight.reshape(channels, conv_kernel_size)
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token].reshape(channels, 1)
        history = torch.cat((conv_state, current), dim=1)
        conv_state = history[:, 1:].to(conv_state.dtype)
        order = range(conv_kernel_size)
        if accumulation_order == "current_first":
            order = (conv_kernel_size - 1, *range(conv_kernel_size - 1))
        value = torch.zeros(channels, device=qkv.device, dtype=torch.float32)
        for index in order:
            if round_products:
                value = value + (history[:, index * dilation] * weight[:, index].to(qkv.dtype)).float()
            else:
                value = torch.addcmul(value, history[:, index * dilation].float(), weight[:, index].float())
        if round_before_activation:
            value = value.to(qkv.dtype).float()
        if value.is_cuda and torch.version.hip is None:
            from flagmega.compiler.core.evaluator.math_ref.fp_emulation.activation import fast_silu
            activated = fast_silu(value)
        else:
            activated = torch.nn.functional.silu(value)
        outputs.append(activated.to(dtype=qkv.dtype))
        if token < len(token_states):
            token_states[token].update_convolution_layer(conv_state, 0)
    state_out = state if state_out is None else state_out
    if readonly_state:
        return torch.stack(outputs), state
    if isinstance(state_out, GatedDeltaNetState):
        state_out.update_convolution_layer(conv_state, 0)
    elif isinstance(state_out, PleState):
        state_out.update_history_layer(conv_state.transpose(0, 1).contiguous(), 0)
    else:
        state_out = conv_state.contiguous()
    return torch.stack(outputs), state_out


@register_evaluator("nn.gated_delta_net")
def evaluate_gated_delta_net(cls, node, arguments, context):
    if node.attrs.get("variant") == "kda":
        return evaluate_kda(cls, node, arguments, context)
    outputs = cls.state_out.read(arguments)
    return gated_delta_net_recurrent_core(
        state=cls.state.read(arguments),
        qkv=cls.qkv.read(arguments),
        z=cls.z.read(arguments),
        projection_input=cls.projection_input.read(arguments),
        b_weight=cls.b_weight.read(arguments),
        a_weight=cls.a_weight.read(arguments),
        a_log=cls.a_log.read(arguments),
        dt_bias=cls.dt_bias.read(arguments),
        norm_weight=cls.norm_weight.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
        state_out=None if node.attrs.get("deferred_updates") else (outputs[0] if outputs else None),
        updates=outputs[0] if node.attrs.get("deferred_updates") else None,
    )


def evaluate_kda(cls, node, arguments, context):
    torch = context.torch
    heads, width = (node.attrs[name] for name in ("num_value_heads", "key_head_dim"))
    state = cls.state.read(arguments).float()
    state_shape = state.shape
    state = state.reshape(heads, width, width)
    qkv = cls.qkv.read(arguments).float()
    query, key, value = (part.reshape(-1, heads, width) for part in qkv.chunk(3, dim=-1))
    epsilon = node.attrs["qk_norm_epsilon"]
    query = query * (query.square().sum(-1, keepdim=True) + epsilon).rsqrt() * width ** -0.5
    key = key * (key.square().sum(-1, keepdim=True) + epsilon).rsqrt()
    forget = torch.nn.functional.linear(cls.projection_input.read(arguments), cls.a_weight.read(arguments))
    forget = forget.float().reshape(-1, heads, width) + cls.dt_bias.read(arguments).float()
    decay = (node.attrs["lower_bound"] * (forget * cls.a_log.read(arguments).float()).sigmoid()).exp()
    beta = cls.b_weight.read(arguments).float().sigmoid().reshape(-1, heads, 1)
    readouts = []
    for q, k, v, d, b in zip(query, key, value, decay, beta, strict=True):
        state = state * d.unsqueeze(-1)
        delta = (v - (state * k.unsqueeze(-1)).sum(-2)) * b
        state = state + k.unsqueeze(-1) * delta.unsqueeze(-2)
        readouts.append((state * q.unsqueeze(-1)).sum(-2))
    gate = cls.z.read(arguments)
    output = torch.stack(readouts).to(gate.dtype).float()
    output = output * (output.square().mean(-1, keepdim=True) + node.attrs["epsilon"]).rsqrt()
    output = output * cls.norm_weight.read(arguments).float() * gate.reshape(-1, heads, width).float().sigmoid()
    return output.reshape_as(gate).to(gate.dtype), state.reshape(state_shape)


@register_evaluator("nn.gdn_state_slice")
def evaluate_gdn_state_slice(cls, node, arguments, context):
    state = cls.state.read(arguments)
    if not isinstance(state, (GatedDeltaNetState, GatedDeltaNetUpdates, PleState)):
        raise EvaluationError("State slice requires recurrent state backing.")
    layer_id = int(cls.layer_id.read(arguments).item())
    return state.__flagmega_ref_slice__(layer_id)


@register_evaluator("nn.dynamic_conv")
def evaluate_dynamic_conv(cls, node, arguments, context):
    torch = context.torch
    value = cls.value.read(arguments)
    dynamic_weights = cls.dynamic_weights.read(arguments).float()
    base_kernel = cls.base_kernel.read(arguments).float()
    side = int(node.attrs["side"])
    group_size = int(node.attrs["group_size"])
    kernel_size = int(node.attrs["kernel_size"])
    seq_len, hidden = value.shape
    groups = hidden // group_size
    xf = value.float()
    dyn = dynamic_weights.reshape(seq_len, 2, kernel_size, groups)
    accum = torch.zeros_like(xf)
    for tap in range(kernel_size):
        coeff = base_kernel[side, tap].unsqueeze(0) + dyn[:, side, tap, :].repeat_interleave(group_size, dim=-1)
        if tap == 0:
            shifted = xf
        elif tap >= seq_len:
            shifted = torch.zeros_like(xf)
        else:
            zeros = torch.zeros((tap, hidden), dtype=torch.float32, device=xf.device)
            shifted = torch.cat((zeros, xf[:seq_len - tap]), dim=0)
        accum = accum + coeff * shifted
    return accum.to(value.dtype)
