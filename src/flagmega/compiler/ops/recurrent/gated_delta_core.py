# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Evaluate the gated delta recurrence and its persistent state."""

from __future__ import annotations

import math

from flagmega.abi.states.gdn import GatedDeltaNetState, advance_recurrent_state
from flagmega.compiler.core.evaluator.providers.tensor_helpers import reference_torch
from flagmega.errors import EvaluationError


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
    updates=None,
):
    torch = torch or reference_torch("Gated delta net evaluation requires PyTorch.")
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}.")
    if state.config.is_ragged:
        target = state if state_out is None else state_out
        preprojected = attrs.get("preprojected_gates", False)
        outputs = [
            gated_delta_net_recurrent_core(
                state=state.slot_view(slot), qkv=qkv[begin:end], z=z[begin:end],
                projection_input=projection_input[begin:end],
                b_weight=b_weight[begin:end] if preprojected else b_weight,
                a_weight=a_weight[begin:end] if preprojected else a_weight, a_log=a_log, dt_bias=dt_bias,
                norm_weight=norm_weight, attrs=attrs, torch=torch, state_out=target.slot_view(slot),
            )[0]
            for slot, (begin, end) in state.sequence_ranges(qkv.shape[0])
        ]
        return torch.cat(outputs), target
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
    stored = []
    if updates is not None:
        for update in updates.pending(0, key_head_dim):
            recurrent_state = advance_recurrent_state(recurrent_state, *update)
        state.update_recurrent_layer(recurrent_state, 0)
    from flagmega.ir.formats.block_scaled import ggml_q8_1_dequantize, quantize_native_activation
    from flagmega.ir.formats.quantized import native_linear
    def project(weight, encoding):
        if encoding is not None:
            if attrs.get("packed_projection_q8_1", False):
                return native_linear(ggml_q8_1_dequantize(projection_input), weight, encoding,
                                     output_dtype=torch.float32)
            operand = quantize_native_activation(projection_input, attrs.get("projection_activation_quantization"))
            return native_linear(operand, weight, encoding, output_dtype=projection_input.dtype)
        return torch.matmul(projection_input, weight.to(projection_input.dtype).transpose(0, 1))
    if attrs.get("preprojected_gates"):
        b_projection, a_projection = b_weight, a_weight
    else:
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
        update = (key, value.float(), beta, torch.exp(decay_log).reshape(num_value_heads))
        recurrent_state = advance_recurrent_state(recurrent_state, *update)
        stored.append(update)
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
    if updates is not None:
        updates.store(0, stored)
        return torch.cat(outputs, dim=0), state
    state_out = state if state_out is None else state_out
    state_out.update_recurrent_layer(recurrent_state, 0)
    return torch.cat(outputs, dim=0), state_out
