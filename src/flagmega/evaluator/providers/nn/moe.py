# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for moe operators."""

from __future__ import annotations

from dataclasses import replace

from flagmega.errors import EvaluationError
from flagmega.evaluator.providers.tensor_helpers import scaled_projection
from flagmega.ir.core.model import Node
from flagmega.ir.formats.block_scaled import block_scaled_linear, ggml_q8_1_dequantize
from flagmega.ir.formats.quantized import block_elements, native_linear
from flagmega.ir.ops.math.matmul import MatMul
from flagmega.ir.ops.nn.moe.quantized_moe_decode import packed_expert_layout
from flagmega.ir.ops.nn.moe.sparse_experts_combine import evaluate_combine
from flagmega.ir.ops.nn.moe.sparse_experts_common import element_type, pack_result, unpack_value, validate_expert_ids
from flagmega.ir.ops.nn.moe.sparse_experts_down import evaluate_down
from flagmega.ir.ops.nn.moe.sparse_experts_gate_up import evaluate_gate_up
from flagmega.ir.ops.nn.moe.staged_routing import StagedRouting
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_partitioned_sparse_experts_down(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    activation = unpack_value(values["activations"], context.types[node.inputs[0]])
    ids, weights = values["router_expert_ids"], values["down_weight"]
    validate_expert_ids(ids, weights.shape[0])
    p, t, r, h = weights.shape[1], activation.shape[0], activation.shape[1], weights.shape[2]
    result = activation.new_empty((p, t, r, h), dtype=context.torch.float32)
    dtype = context.torch_dtype(element_type(tensor_of(context.types[node.inputs[0]]).dtype))
    for partition in range(p):
        for token in range(t):
            for route in range(r):
                expert = int(ids[token, route])
                projected = scaled_projection(activation[token, route, partition], weights[expert, partition],
                    values["down_input_scale"][expert], values["down_proj_scale"][expert, partition],
                    block_n=node.attrs["weight_block_n"], block_k=node.attrs["weight_block_k"],
                    activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"))
                if node.attrs["round_projection"]:
                    projected = projected.to(dtype).float()
                result[partition, token, route] = projected
    return pack_result(result, node.type, context)


def evaluate_routed_bank_down(cls, node, arguments, context):
    value, ids, bank, scores = arguments
    torch = context.torch
    selected = bank.index_select(0, ids.reshape(-1).long())
    encoding = node.attrs["weight_encoding"]
    block = block_elements(encoding)
    mode = node.attrs["activation_quantization"]
    scale = value.new_ones((bank.shape[1], value.shape[1] // block))
    result = None
    for activation, weight, score in zip(value.split(1), selected, scores[0], strict=True):
        down = block_scaled_linear(
            activation, weight, scale, block_n=1, block_k=block, output_dtype=torch.float32,
            weight_encoding=encoding, activation_quantization="dynamic_fp8" if mode == "none" else mode,
        )
        weighted = down * score
        result = weighted if result is None else result + weighted
    return result


def evaluate_routed_bank_gate_up(cls, node, arguments, context):
    value, ids, gate, up = arguments
    torch = context.torch
    if node.attrs["activation_quantization"] == "ggml_q8_1_fp32":
        value = ggml_q8_1_dequantize(value, fp32=True)
    encoding = node.attrs["weight_encoding"]
    chosen = ids.reshape(-1).long()
    rows = gate.shape[1]
    gate, up = (native_linear(value, bank.index_select(0, chosen).flatten(0, 1), encoding).reshape(-1, rows)
                for bank in (gate, up))
    return torch.nn.functional.silu(gate) * up


def evaluate_router_staged_top_k(cls, node, arguments, context):
    logits = MatMul.evaluate(replace(node, attrs={"transpose_a": False, "transpose_b": True}), arguments, context)
    return StagedRouting.evaluate(replace(node, attrs=node.attrs["routing"]), (logits, None), context)


def evaluate_sparse_experts(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    operands = tuple(Node(name, "builtin.var", (), context.types[name]) for name in node.inputs)
    dispatch, gate, down, combine = cls.stage_calls(operands, node.attrs, name=node.id)
    values["dispatched"] = (
        values["q"].unsqueeze(1).expand(-1, values["router_expert_ids"].shape[1], *values["q"].shape[1:])
    )
    values["activations"] = evaluate_gate_up(values, dispatch.type, gate.type, gate.attrs,
                                             context)
    projected = evaluate_down(values, gate.type, down.type, down.attrs, context)
    from flagmega.ir.ops.nn.moe.sparse_experts_combine import evaluate_combine
    return evaluate_combine(projected, values["router_expert_weights"], down.type, combine.type, combine.attrs, context)


def evaluate_sparse_experts_combine(cls, node, arguments, context):
    return evaluate_combine(arguments[0], arguments[1], context.types[node.inputs[0]], node.type, node.attrs, context)


def evaluate_sparse_experts_dispatch(cls, node, arguments, context):
    value, ids = arguments
    return value.unsqueeze(1).expand(value.shape[0], ids.shape[1], *value.shape[1:]).contiguous()


def evaluate_sparse_experts_down(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    return evaluate_down(values, context.types[cls.activations.read(node.inputs)], node.type, node.attrs, context)


def evaluate_sparse_experts_gate_up(cls, node, arguments, context):
    values = {parameter.name: parameter.read(arguments) for parameter in cls.input_parameters}
    return evaluate_gate_up(values, context.types[cls.dispatched.read(node.inputs)], node.type, node.attrs, context)


def evaluate_staged_routing(cls, node, arguments, context):
    logits = cls.value.read(arguments)
    bias = cls.bias.read(arguments)
    axis, k = int(node.attrs["axis"]), int(node.attrs["k"])
    scores = logits.float()
    if node.attrs["scoring"] == "softmax":
        if node.attrs.get("arithmetic") == "exp_grouped_reciprocal":
            scores = context.torch.exp(scores - scores.amax(dim=axis, keepdim=True))
            padded = context.torch.nn.functional.pad(scores, (0, max(0, 8 - scores.shape[-1])))
            groups = padded.reshape(*padded.shape[:-1], padded.shape[-1] // 8, 8)
            total = context.torch.zeros_like(groups[..., 0])
            for column in range(8):
                total = total + groups[..., column]
            lanes = context.torch.arange(total.shape[-1], device=total.device)
            mask = total.shape[-1] // 2
            while mask:
                total = total + total.index_select(-1, lanes ^ mask)
                mask //= 2
            scores = scores * (1. / total[..., :1])
        else:
            scores = context.torch.softmax(scores, dim=axis)
    elif node.attrs.get("arithmetic", "standard") == "tanh_scaled_reciprocal":
        scores = context.torch.tanh(scores * 0.5) * 0.5 + 0.5
    else:
        scores = context.torch.sigmoid(scores)
    choice = scores if bias is None else scores + bias.float()
    order = context.torch.argsort(choice, dim=axis, descending=True, stable=True).narrow(axis, 0, k)
    selected = scores.gather(axis, order)
    weights = selected
    if node.attrs.get("arithmetic") == "exp_grouped_reciprocal":
        total = context.torch.zeros_like(selected[..., :1])
        for index in range(k):
            total = total + selected[..., index:index + 1]
        scale = float(node.attrs["scaling"])
        if node.attrs["normalize"]:
            scale = context.torch.full_like(total, scale) / context.torch.where(total > 0., total, 1.)
        return weights * scale, order.to(getattr(context.torch, node.attrs["index_dtype"]))
    if node.attrs.get("arithmetic", "standard") == "tanh_scaled_reciprocal":
        # Descending butterfly over a zero-padded power-of-two tile.
        # CPU tanh is diagnostic; the CUDA contract uses libdevice tanhf.
        total = context.torch.nn.functional.pad(selected, (0, (1 << (k - 1).bit_length()) - k))
        while total.shape[-1] > 1:
            half = total.shape[-1] // 2
            total = total[..., :half] + total[..., half:]
        scale = float(node.attrs["scaling"])
        if node.attrs["normalize"]:
            scale = context.torch.full_like(total, scale) / (total + 1e-20)
        return weights * scale, order.to(getattr(context.torch, node.attrs["index_dtype"]))
    if node.attrs["normalize"]:
        weights = weights / weights.sum(dim=axis, keepdim=True)
    weights = weights * float(node.attrs["scaling"])
    return weights, order.to(getattr(context.torch, node.attrs["index_dtype"]))


def evaluate_routed_experts(cls, node, arguments, context):
    from flagmega.evaluator.math_ref.quantized.routed_experts import evaluate
    return evaluate(node, arguments, context)


def _decode_bank(weight, encoding, torch):
    from flagmega.ir.formats.quantized import decode_native_rows
    experts, rows, row_bytes = (int(size) for size in weight.shape)
    flat = weight.reshape(experts * rows, row_bytes)
    decoded = decode_native_rows(flat, encoding)
    return decoded.reshape(experts, rows, decoded.shape[1])


def quantized_moe_decode(*, value, router_weight, gate_weight, up_weight, down_weight, attrs, torch=None):
    torch = torch or _torch()
    top_k = int(attrs["top_k"])
    wide = value.float()
    logits = torch.matmul(wide, router_weight.float().transpose(0, 1))
    probabilities = torch.softmax(logits, dim=-1)
    scores, ids = torch.topk(probabilities, top_k, dim=-1)
    scores = scores / scores.sum(dim=-1, keepdim=True)
    gate_bank = _decode_bank(gate_weight, attrs["gate_weight_encoding"], torch)
    up_bank = _decode_bank(up_weight, attrs["up_weight_encoding"], torch)
    down_bank = _decode_bank(down_weight, attrs["down_weight_encoding"], torch)
    # each token row routes independently (decode: one row, prefill: N rows)
    output = torch.zeros((wide.shape[0], down_bank.shape[1]), dtype=torch.float32)
    for row in range(wide.shape[0]):
        token = wide[row:row + 1]
        for slot in range(top_k):
            expert = int(ids[row, slot])
            gate = torch.matmul(token, gate_bank[expert].transpose(0, 1))
            up = torch.matmul(token, up_bank[expert].transpose(0, 1))
            activated = torch.nn.functional.silu(gate) * up
            projection = torch.matmul(activated, down_bank[expert].transpose(0, 1))
            output[row:row + 1] = output[row:row + 1] + float(scores[row, slot]) * projection
    return output.to(value.dtype)


def quantized_moe_shared_decode(*, value, router_weight, gate_weight, up_weight, down_weight, shared_gate_weight,
                                shared_up_weight, shared_down_weight, shared_gate_row, attrs, context=None):
    """Reference: the unfused graph's op chain, boundary for boundary."""
    from flagmega.ir.formats.quantized import native_linear
    from flagmega.ir.ops.math.matmul import matmul_value
    torch = context.torch if context is not None else _torch()
    routed = quantized_moe_decode(value=value, router_weight=router_weight, gate_weight=gate_weight,
                                  up_weight=up_weight, down_weight=down_weight, attrs=attrs, torch=torch)
    # nn.matmul_glu (native): FP32 projections, one BF16 boundary after SiLU*up.
    gate = native_linear(value, shared_gate_weight, attrs["shared_gate_weight_encoding"], output_dtype=torch.float32)
    up = native_linear(value, shared_up_weight, attrs["shared_up_weight_encoding"], output_dtype=torch.float32)
    activated = (torch.nn.functional.silu(gate) * up).to(value.dtype)
    # math.matmul (BF16 out) -> math.sigmoid -> broadcast -> math.mul.
    if context is not None:
        signal = matmul_value(value, shared_gate_row.transpose(-2, -1), None, context)
    else:
        signal = (value @ shared_gate_row.transpose(-2, -1)).to(value.dtype)
    sigmoid = signal.float().sigmoid().to(value.dtype)
    gated = activated * sigmoid
    shared = native_linear(gated, shared_down_weight, attrs["shared_down_weight_encoding"])
    return routed + shared


def unpack_expert_bank(bank, hidden, intermediate, gate_encoding, down_encoding):
    """Inverse of the packed layout: the three GGUF banks as [E, rows, row_bytes] views."""
    gate_row, down_row, down_offset, expert_bytes = packed_expert_layout(hidden, intermediate, gate_encoding,
                                                                         down_encoding)
    experts = int(bank.shape[0])
    gate_up = bank[:, :down_offset].reshape(experts, intermediate, 2, gate_row)
    down = bank[:, down_offset:expert_bytes].reshape(experts, hidden, down_row)
    return gate_up[:, :, 0, :], gate_up[:, :, 1, :], down


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("QuantizedMoeDecode evaluation requires PyTorch.") from error
    return torch


def evaluate_quantized_moe_decode(cls, node, arguments, context):
    return quantized_moe_decode(
        value=cls.value.read(arguments),
        router_weight=cls.router_weight.read(arguments),
        gate_weight=cls.gate_weight.read(arguments),
        up_weight=cls.up_weight.read(arguments),
        down_weight=cls.down_weight.read(arguments),
        attrs=node.attrs,
        torch=context.torch,
    )


def evaluate_quantized_moe_shared_decode(cls, node, arguments, context):
    return quantized_moe_shared_decode(
        value=cls.value.read(arguments),
        router_weight=cls.router_weight.read(arguments),
        gate_weight=cls.gate_weight.read(arguments),
        up_weight=cls.up_weight.read(arguments),
        down_weight=cls.down_weight.read(arguments),
        shared_gate_weight=cls.shared_gate_weight.read(arguments),
        shared_up_weight=cls.shared_up_weight.read(arguments),
        shared_down_weight=cls.shared_down_weight.read(arguments),
        shared_gate_row=cls.shared_gate_row.read(arguments),
        attrs=node.attrs,
        context=context,
    )


def evaluate_quantized_moe_packed_shared_decode(cls, node, arguments, context):
    value = cls.value.read(arguments)
    gate, up, down = unpack_expert_bank(cls.expert_bank.read(arguments), int(value.shape[1]),
                                        int(node.attrs["intermediate_size"]),
                                        node.attrs["gate_weight_encoding"], node.attrs["down_weight_encoding"])
    return quantized_moe_shared_decode(
        value=value,
        router_weight=cls.router_weight.read(arguments),
        gate_weight=gate,
        up_weight=up,
        down_weight=down,
        shared_gate_weight=cls.shared_gate_weight.read(arguments),
        shared_up_weight=cls.shared_up_weight.read(arguments),
        shared_down_weight=cls.shared_down_weight.read(arguments),
        shared_gate_row=cls.shared_gate_row.read(arguments),
        attrs=node.attrs,
        context=context,
    )


HANDLERS = {
    "nn.partitioned_sparse_experts_down": evaluate_partitioned_sparse_experts_down,
    "nn.quantized_moe_decode": evaluate_quantized_moe_decode,
    "nn.quantized_moe_packed_shared_decode": evaluate_quantized_moe_packed_shared_decode,
    "nn.quantized_moe_shared_decode": evaluate_quantized_moe_shared_decode,
    "nn.routed_bank_down": evaluate_routed_bank_down,
    "nn.routed_bank_gate_up": evaluate_routed_bank_gate_up,
    "nn.router_staged_topk": evaluate_router_staged_top_k,
    "nn.sparse_experts": evaluate_sparse_experts,
    "nn.sparse_experts_combine": evaluate_sparse_experts_combine,
    "nn.sparse_experts_dispatch": evaluate_sparse_experts_dispatch,
    "nn.sparse_experts_down": evaluate_sparse_experts_down,
    "nn.sparse_experts_gate_up": evaluate_sparse_experts_gate_up,
    "nn.staged_routing": evaluate_staged_routing,
    **dict.fromkeys(
    ("nn.routed_experts_hidden_q8", "nn.routed_experts_gather", "nn.routed_experts_gate_up",
     "nn.routed_experts_swiglu_q8", "nn.routed_experts_down", "nn.routed_experts_combine"),
    evaluate_routed_experts,
    ),
}
