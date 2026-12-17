# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for quantized operators."""

from __future__ import annotations

from math import prod

from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.types.distributed_inference import tensor_of


def evaluate_gated_block_scaled_mat_mul(cls, node, arguments, context):
    projection = BlockScaledMatMul.evaluate(node, arguments[:3], context)
    gate = arguments[3]
    return (projection[:, None, :] * gate[:, :, None]).flatten(1)


def evaluate_mat_mul_glu(cls, node, arguments, context):
    from flagmega.ir.ops.compute_profile import require_host_reference
    require_host_reference(node, key="native_compute_profile", default="f32")
    native = node.attrs.get("gate_weight_encoding") is not None
    output_dtype = context.torch_dtype(tensor_of(node.type).dtype)
    projection_dtype = context.torch.float32 if native else output_dtype
    gate = block_scaled_linear(
        cls.value.read(arguments), cls.gate_weight.read(arguments), cls.gate_scale.read(arguments),
        weight_encoding=node.attrs.get("gate_weight_encoding"),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=projection_dtype,
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
    )
    up = block_scaled_linear(
        cls.value.read(arguments), cls.up_weight.read(arguments), cls.up_scale.read(arguments),
        weight_encoding=node.attrs.get("up_weight_encoding"),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=projection_dtype,
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
    )
    if node.attrs["gate_clamp_max"] is not None:
        gate = context.torch.clamp(gate, max=node.attrs["gate_clamp_max"])
    if node.attrs["up_clamp"] is not None:
        up = context.torch.clamp(up, min=-node.attrs["up_clamp"], max=node.attrs["up_clamp"])
    return (context.torch.nn.functional.silu(gate) * up).to(output_dtype)


def evaluate_packed_mat_mul_glu(cls, node, arguments, context):
    gate_weight = cls.gate_weight.read(arguments)
    up_weight = cls.up_weight.read(arguments)
    common = {
        "block_n": int(cls.weight_block_n.read(arguments, node.attrs)),
        "block_k": int(cls.weight_block_k.read(arguments, node.attrs)),
        "output_dtype": context.torch_dtype(tensor_of(node.type).dtype),
        "activation_quantization": node.attrs.get("activation_quantization", "dynamic_fp8"),
    }
    gate = block_scaled_linear(
        cls.value.read(arguments), gate_weight.reshape(gate_weight.shape[0], -1),
        cls.gate_scale.read(arguments), **common)
    up = block_scaled_linear(
        cls.value.read(arguments), up_weight.reshape(up_weight.shape[0], -1),
        cls.up_scale.read(arguments), **common)
    if node.attrs["gate_clamp_max"] is not None:
        gate = context.torch.clamp(gate, max=node.attrs["gate_clamp_max"])
    if node.attrs["up_clamp"] is not None:
        limit = node.attrs["up_clamp"]
        up = context.torch.clamp(up, min=-limit, max=limit)
    return context.torch.nn.functional.silu(gate) * up


def evaluate_partitioned_block_scaled_linear(cls, node, arguments, context):
    value, weight, scales = arguments
    value = value.reshape(value.shape[0], -1)
    parts, bk = node.attrs["partitions"], node.attrs["weight_block_k"]
    span = weight.shape[1] // parts
    values = [block_scaled_linear(value[:, p * span:(p + 1) * span], weight[:, p * span:(p + 1) * span],
                scales[:, p * span // bk:(p + 1) * span // bk], block_n=node.attrs["weight_block_n"], block_k=bk,
                output_dtype=context.torch.bfloat16, activation_quantization=node.attrs["activation_quantization"])
              for p in range(parts)]
    result = context.torch.stack(values)
    kind = tensor_of(node.type)
    return result.reshape(*(d.fixed_value for d in kind.shape), *getattr(kind.dtype, "lanes", ()))


def evaluate_requantize_block_scaled_fp8(cls, node, arguments, context):
    torch = context.torch
    weight, old_scale = (parameter.read(arguments) for parameter in cls.input_parameters)
    bn, bk = int(node.attrs["block_n"]), int(node.attrs["block_k"])
    n, k = weight.shape[-2:]
    ng, kg = (n + bn - 1) // bn, (k + bk - 1) // bk
    new_weight = torch.empty(weight.shape, dtype=weight.dtype, device=weight.device)
    new_scale = torch.empty(old_scale.shape, dtype=old_scale.dtype, device=old_scale.device)
    if weight.numel() == 0:
        return new_weight, new_scale
    batches = prod(weight.shape[:-2])
    source = weight.reshape(batches, n, k)
    scales = old_scale.reshape(batches, ng, kg)
    codes_out = new_weight.reshape(batches, n, k)
    scales_out = new_scale.reshape(batches, ng, kg)
    # Bound wide intermediates to approximately one million scalars even
    # for an expert bank. Output codes/scales are the only full-size data.
    block_rows = max(1, (1 << 20) // (bn * kg * bk))
    for batch in range(batches):
        for first in range(0, ng, block_rows):
            last = min(first + block_rows, ng)
            begin, end = first * bn, min(last * bn, n)
            expanded = scales[batch, first:last].repeat_interleave(bn, 0).repeat_interleave(bk, 1)
            wide = source[batch, begin:end].float() * expanded[:end - begin, :k]
            wide = torch.nn.functional.pad(wide, (0, kg * bk - k, 0, (last - first) * bn - (end - begin)))
            blocks = wide.reshape(last - first, bn, kg, bk)
            amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(node.attrs["minimum_amax"])
            if node.attrs.get("scale_division", "rn") == "reciprocal_multiply":
                linear_scale = amax * amax.new_tensor(1. / 448.)
            else:
                # A device tensor divisor preserves true FP32 division.
                linear_scale = amax / amax.new_tensor(448.)
            target_scale = torch.pow(2., torch.ceil(torch.log2(linear_scale)))
            quantized = (blocks / target_scale).to(torch.float8_e4m3fn)
            codes_out[batch, begin:end].copy_(quantized.reshape((last - first) * bn, kg * bk)[:end - begin, :k])
            scales_out[batch, first:last].copy_(target_scale.reshape(last - first, kg))
    return new_weight, new_scale


def evaluate_swiglu_block_scaled_mat_mul(cls, node, arguments, context):
    gate = BlockScaledMatMul.evaluate(node, arguments[:3], context)
    up = BlockScaledMatMul.evaluate(node, (arguments[0], *arguments[3:]), context)
    activated = (gate * gate.sigmoid() if node.attrs["explicit_sigmoid"]
                 else context.torch.nn.functional.silu(gate))
    return activated * up


HANDLERS = {
    "nn.gated_block_scaled_matmul": evaluate_gated_block_scaled_mat_mul,
    "nn.matmul_glu": evaluate_mat_mul_glu,
    "nn.packed_matmul_glu": evaluate_packed_mat_mul_glu,
    "nn.partitioned_block_scaled_linear": evaluate_partitioned_block_scaled_linear,
    "nn.requantize_block_scaled_fp8": evaluate_requantize_block_scaled_fp8,
    "nn.swiglu_block_scaled_matmul": evaluate_swiglu_block_scaled_mat_mul,
}
