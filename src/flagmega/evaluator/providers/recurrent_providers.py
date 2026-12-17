# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference handlers for recurrent operations."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from flagmega.abi.states.gdn import GatedDeltaNetState
from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.tensor_helpers import reference_torch
from flagmega.ir.state_schemas.gdn import GatedDeltaNetStateDimKind


def evaluate_delta_rule_gates(cls, node, arguments, context):
    torch = context.torch
    a, b, a_log, bias = (parameter.read(arguments).float() for parameter in cls.input_parameters)
    exp = (lambda value: torch.exp2(value * 1.4426950408889634)) if a.is_cuda else torch.exp
    x = a + bias
    softplus = torch.where(x > 0, x + torch.log(1. + exp(-x)), torch.log(1. + exp(x)))
    softplus = torch.where(x <= node.attrs["softplus_threshold"], softplus, x)
    g = -exp(a_log) * softplus
    alpha = exp(g) if node.attrs["alpha_exp_mode"] == "fast" else g.exp()
    if a.is_cuda and torch.version.hip is None:
        from flagmega.evaluator.cuda_activation_math import fast_sigmoid
        beta = fast_sigmoid(b)
    else:
        beta = b.sigmoid()
    return alpha, beta


def evaluate_delta_rule_log_prefix(cls, node, arguments, context):
    return delta_rule_log_prefix(cls.alpha.read(arguments), block_size=node.attrs["block_size"],
                                 scan_group_size=node.attrs["scan_group_size"], epsilon=node.attrs["epsilon"],
                                 log2_mode=node.attrs["log2_mode"],
                                 torch=context.torch)


def delta_rule_log_prefix(alpha, *, block_size=64, scan_group_size=32, epsilon=1e-10,
                          log2_mode="fast", torch):
    from flagmega.evaluator.cuda_log_math import log2
    tokens, heads = alpha.shape
    blocks = (tokens + block_size - 1) // block_size
    values = alpha.new_ones((blocks * block_size, heads))
    values[:tokens] = alpha
    # Padding has log decay zero, including when epsilon is large enough to
    # change log2(1 + epsilon); it is not an extra recurrence step.
    valid = torch.arange(blocks * block_size, device=alpha.device) < tokens
    values = torch.where(valid[:, None], log2(values + epsilon, mode=log2_mode, torch=torch), 0)
    values = values.reshape(blocks, block_size, heads).transpose(1, 2)
    groups = values.reshape(blocks, heads, block_size // scan_group_size, scan_group_size)
    distance = 1
    while distance < scan_group_size:
        groups = torch.cat((groups[..., :distance], groups[..., distance:] + groups[..., :-distance]), dim=-1)
        distance *= 2
    groups = groups.clone()
    for group in range(1, block_size // scan_group_size):
        groups[..., group, :] += groups[..., group - 1, -1:]
    return groups.reshape(blocks, heads, block_size).contiguous()


def evaluate_gdn_convolution(cls, node, arguments, context):
    outputs = cls.state_out.read(arguments)
    return gated_delta_net_convolution(
        qkv=cls.qkv.read(arguments),
        state=cls.state.read(arguments),
        conv_weight=cls.conv_weight.read(arguments),
        conv_kernel_size=int(node.attrs["conv_kernel_size"]),
        round_products=bool(node.attrs.get("round_products", True)),
        round_before_activation=bool(node.attrs.get("round_before_activation", True)),
        accumulation_order=str(node.attrs.get("accumulation_order", "current_first")),
        torch=context.torch,
        state_out=outputs[0] if outputs else None,
    )


def gated_delta_net_convolution(
    *,
    qkv,
    state,
    conv_weight,
    conv_kernel_size: int,
    round_products: bool = True,
    round_before_activation: bool = True,
    accumulation_order: str = "current_first",
    torch=None,
    state_out=None,
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(
            f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}."
        )
    conv_dim = int(qkv.shape[-1])
    if state.config.conv_dim != conv_dim or state.config.conv_kernel_size != conv_kernel_size:
        raise EvaluationError(
            "Packed GatedDeltaNet convolution state configuration does not match the operation."
        )
    conv_state = state.convolution_layer(0)
    weight = conv_weight.reshape(conv_dim, conv_kernel_size).to(dtype=qkv.dtype)
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token].reshape(conv_dim, 1)
        history = torch.cat((conv_state, current), dim=1)
        conv_state = history[:, 1:]
        order = range(conv_kernel_size)
        if accumulation_order == "current_first":
            order = (conv_kernel_size - 1, *range(conv_kernel_size - 1))
        value = torch.zeros(conv_dim, device=qkv.device, dtype=torch.float32)
        for index in order:
            if round_products:
                value = value + (history[:, index] * weight[:, index]).float()
            else:
                value = torch.addcmul(value, history[:, index].float(), weight[:, index].float())
        if round_before_activation:
            value = value.to(qkv.dtype).float()
        if value.is_cuda and torch.version.hip is None:
            from flagmega.evaluator.cuda_activation_math import fast_silu
            activated = fast_silu(value)
        else:
            activated = torch.nn.functional.silu(value)
        outputs.append(activated.to(dtype=qkv.dtype))
    state_out = state if state_out is None else state_out
    state_out.update_convolution_layer(conv_state, 0)
    return torch.stack(outputs), state_out


def evaluate_gdn_recurrent_core(cls, node, arguments, context):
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
        state_out=outputs[0] if outputs else None,
    )


def evaluate_gdn_state_slice(cls, node, arguments, context):
    state = cls.state.read(arguments)
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError("GatedDeltaNetStateSlice requires GatedDeltaNetState backing.")
    layer_id = int(cls.layer_id.read(arguments).item())
    state._validate_layer(layer_id)
    if any(layout[0] != GatedDeltaNetStateDimKind.NUM_LAYERS
           for layout in (state.config.convolution_layout, state.config.recurrent_layout)):
        raise EvaluationError("GatedDeltaNetStateSlice requires a leading layer axis.")
    return GatedDeltaNetState(state.convolution[layer_id:layer_id + 1], state.recurrent[layer_id:layer_id + 1],
                              replace(state.config, num_layers=1))


def evaluate_gdn_fused_q8(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.iq4_xs_q8_1 import evaluate_prepare
    from flagmega.ir.formats.iq4_xs_q8_1 import NUMERICAL_PROFILE

    state, qkv, weight, z, x, wb, wa, a_log, dt, gamma, *outputs = arguments
    state_out = outputs[0] if outputs else None
    value_heads = a_log.numel()
    value_dim = gamma.numel()
    key_dim = state.config.key_head_dim
    value_width = value_heads * value_dim
    key_heads = (qkv.shape[-1] - value_width) // (2 * key_dim)
    qkv, _ = gated_delta_net_convolution(
        qkv=qkv,
        state=state,
        conv_weight=weight,
        conv_kernel_size=weight.shape[-1],
        torch=context.torch,
        state_out=state_out,
        **{name: node.attrs[name] for name in cls.convolution_attributes},
    )
    attrs = {name: node.attrs[name] for name in cls.recurrent_attributes}
    attrs.update(num_key_heads=key_heads, num_value_heads=value_heads, key_head_dim=key_dim, value_head_dim=value_dim,
                 a_weight_encoding="IQ4_XS", b_weight_encoding="IQ4_XS")
    output, state = gated_delta_net_recurrent_core(
        state=state, qkv=qkv, z=z, projection_input=x, b_weight=wb, a_weight=wa,
        a_log=a_log, dt_bias=dt, norm_weight=gamma, attrs=attrs, torch=context.torch, state_out=state_out,
    )
    q8 = SimpleNamespace(attrs={"logical_k": value_width, "padded_k": value_width, "group_count": value_width // 32,
                                "numerical_profile": NUMERICAL_PROFILE})
    return evaluate_prepare(q8, output, context), state


def gated_delta_net_recurrent_core(
    *,
    state,
    qkv,
    z,
    projection_input,
    b_weight,
    a_weight,
    a_log,
    dt_bias,
    norm_weight,
    attrs,
    torch=None,
    state_out=None,
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}.")
    num_key_heads = int(attrs["num_key_heads"])
    num_value_heads = int(attrs["num_value_heads"])
    key_head_dim = int(attrs["key_head_dim"])
    value_head_dim = int(attrs["value_head_dim"])
    epsilon = float(attrs["epsilon"])
    key_dim = num_key_heads * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_dim = (2 * key_dim) + value_dim
    repeats = num_value_heads // num_key_heads
    if int(qkv.shape[-1]) != conv_dim or int(z.shape[-1]) != value_dim:
        raise EvaluationError("GatedDeltaNet recurrent QKV/Z dimensions do not match attributes.")
    recurrent_state = state.recurrent_layer(0).float()
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize
    from flagmega.ir.formats.quantized import native_linear
    def project(weight, encoding):
        if encoding is not None:
            if attrs.get("packed_projection_q8_1", False):
                return native_linear(ggml_q8_1_dequantize(projection_input), weight, encoding,
                                     output_dtype=torch.float32)
            return native_linear(projection_input, weight, encoding, output_dtype=projection_input.dtype)
        return torch.matmul(projection_input, weight.to(projection_input.dtype).transpose(0, 1))
    b_projection = project(b_weight, attrs.get("b_weight_encoding"))
    a_projection = project(a_weight, attrs.get("a_weight_encoding"))
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token]
        query = current[:key_dim].reshape(num_key_heads, key_head_dim)
        key = current[key_dim:2 * key_dim].reshape(num_key_heads, key_head_dim)
        value = current[2 * key_dim:].reshape(num_value_heads, value_head_dim)
        if attrs.get("value_head_order", "grouped") == "tiled":
            query = query.repeat(repeats, 1).float()
            key = key.repeat(repeats, 1).float()
        else:
            query = query.repeat_interleave(repeats, dim=0).float()
            key = key.repeat_interleave(repeats, dim=0).float()
        norm_epsilon = float(attrs.get("qk_norm_epsilon", 1e-12))
        if attrs.get("qk_norm_mode", "clamp") == "add":
            query = query / torch.sqrt(query.square().sum(dim=-1, keepdim=True) + norm_epsilon)
            key = key / torch.sqrt(key.square().sum(dim=-1, keepdim=True) + norm_epsilon)
        else:
            query = query / torch.clamp(torch.linalg.vector_norm(query, dim=-1, keepdim=True), min=norm_epsilon)
            key = key / torch.clamp(torch.linalg.vector_norm(key, dim=-1, keepdim=True), min=norm_epsilon)
        if attrs.get("round_normalized_qk", False):
            query, key = query.to(qkv.dtype).float(), key.to(qkv.dtype).float()
        beta = torch.sigmoid(b_projection[token].float())
        if attrs.get("round_beta", True):
            beta = beta.to(b_projection.dtype).float()
        gate_input = a_projection[token].float() + dt_bias.float()
        if attrs.get("gate_math_mode", "accurate") == "fast":
            softplus = torch.where(gate_input > 20., gate_input, torch.log(1. + torch.exp(gate_input)))
        else:
            softplus = torch.nn.functional.softplus(gate_input)
        decay_log = -torch.exp(a_log.float()) * softplus
        decayed_state = recurrent_state * torch.exp(decay_log).reshape(num_value_heads, 1, 1)
        recalled = (decayed_state * key.unsqueeze(-1)).sum(dim=1)
        delta = (value.float() - recalled) * beta.unsqueeze(-1)
        recurrent_state = decayed_state + key.unsqueeze(-1) * delta.unsqueeze(1)
        scaled_query = query * (1.0 / math.sqrt(key_head_dim))
        core = (recurrent_state * scaled_query.unsqueeze(-1)).sum(dim=1)
        if attrs.get("round_core", False):
            core = core.to(z.dtype).float()
        inverse_rms = torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        normalized = core * inverse_rms * norm_weight.float()
        gate_input = z[token].float().reshape(num_value_heads, value_head_dim)
        gate = (torch.sigmoid(gate_input) if attrs.get("output_gate", "silu") == "sigmoid"
                else torch.nn.functional.silu(gate_input))
        outputs.append((normalized * gate).reshape(1, value_dim).to(dtype=z.dtype))
    state_out = state if state_out is None else state_out
    state_out.update_recurrent_layer(recurrent_state, 0)
    return torch.cat(outputs, dim=0), state_out


HANDLERS = {
    "nn.delta_rule_gates": evaluate_delta_rule_gates,
    "nn.delta_rule_log_prefix": evaluate_delta_rule_log_prefix,
    "nn.gdn_convolution": evaluate_gdn_convolution,
    "nn.gdn_fused_q8": evaluate_gdn_fused_q8,
    "nn.gdn_recurrent_core": evaluate_gdn_recurrent_core,
    "nn.gdn_state_slice": evaluate_gdn_state_slice,
}
