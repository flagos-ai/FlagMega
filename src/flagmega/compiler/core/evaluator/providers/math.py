# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for math operators."""

from __future__ import annotations

from math import prod

from flagmega.compiler.core.evaluator.providers.quantized_tensor import QuantizedValue, dequantized
from flagmega.compiler.core.evaluator.providers.registry import (
    register_evaluator,
    register_weight_transform,
)
from flagmega.errors import EvaluationError
from flagmega.ir.formats.block_scaled import block_scaled_linear
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
from flagmega.ir.types import VectorType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.vector_storage import pack_physical, unpack_physical


@register_evaluator('math.add')
def evaluate_add(cls, node, arguments, context):
    return cls.lhs.read(arguments) + cls.rhs.read(arguments)


@register_weight_transform("int8_projection")
def evaluate_pack_int8_projection_weight(cls, node, arguments, context):
    codes, scales = arguments
    torch = context.torch
    dequantized = (
        codes.reshape(-1, 4, 64, 32).view(torch.int8).float() * scales.reshape(-1, 4, 64, 1).float()
    ).reshape(-1, 4, 2048)
    amax = dequantized.abs().amax(dim=-1)
    scales = torch.where(amax > 0, amax / 127, 1.0)
    quantized = (dequantized / scales[:, :, None]).round().to(torch.int8)
    return torch.cat((quantized.reshape(-1, 8192).view(torch.uint8), scales.view(torch.uint8)), dim=1)


@register_evaluator("math.block_scaled_matmul")
def evaluate_block_scaled_matmul(cls, node, arguments, context):
    profile = node.attrs.get("native_compute_profile", "f32")
    if profile != "f32":
        raise EvaluationError(
            f"BlockScaledMatMul native_compute_profile={profile!r} requires a validated hardware reference; "
            "no software evaluator is registered."
        )
    dtype = tensor_of(node.type).dtype
    output = block_scaled_linear(
        cls.value.read(arguments),
        cls.weight.read(arguments),
        cls.weight_scale.read(arguments),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=context.torch_dtype(dtype.elem_type if isinstance(dtype, VectorType) else dtype),
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
        weight_dequant_dtype=node.attrs.get("weight_dequant_dtype"),
        weight_encoding=node.attrs.get("weight_encoding"),
    )
    lanes = tuple(node.attrs.get("output_lanes", ()))
    return output.reshape(output.shape[0], output.shape[1] // prod(lanes), *lanes)

@register_evaluator('math.div')
def evaluate_div(cls, node, arguments, context):
    return cls.lhs.read(arguments) / cls.rhs.read(arguments)


@register_evaluator('math.exp')
def evaluate_exp(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().exp().to(value.dtype)


@register_evaluator('math.rsqrt')
def evaluate_rsqrt(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().rsqrt().to(value.dtype)


@register_evaluator('math.matmul')
def evaluate_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    rhs = cls.rhs.read(arguments)
    quantized = isinstance(lhs, QuantizedValue) or isinstance(rhs, QuantizedValue)
    if node.attrs.get("activation_quantization") == "ggml_q8_1_ds4":
        from flagmega.errors import EvaluationError
        from flagmega.ir.formats.block_scaled import ggml_q8_1_affine_linear

        if rhs.packed is None or rhs.scales is not None:
            raise EvaluationError("Stored Q8_1 sums require native Q4_K or Q5_K weight headers.")
        result = ggml_q8_1_affine_linear(lhs, rhs.packed, rhs.type.encoding.name.upper())
        return (result * (rhs.attrs or {}).get("global_scale", 1.0)).to(context.torch_dtype(node.type.dtype))
    if node.attrs.get("activation_quantization") and isinstance(rhs, QuantizedValue):
        lhs = _quantized_matmul_activation(dequantized(lhs), rhs, node.attrs["activation_quantization"])
    lhs, rhs = dequantized(lhs), dequantized(rhs)
    if node.attrs.get("round_product"):
        return (lhs * rhs.to(lhs.dtype)).float().sum(dim=1).to(lhs.dtype).unsqueeze(0)
    if node.attrs["transpose_a"]:
        lhs = lhs.transpose(-2, -1)
    if node.attrs["transpose_b"]:
        rhs = rhs.transpose(-2, -1)
    if quantized:
        return (lhs.float() @ rhs.float()).to(context.torch_dtype(node.type.dtype))
    return matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                        reduction_order=node.attrs.get("reduction_order"))


def _quantized_matmul_activation(lhs, rhs, mode):
    from flagmega.ir.formats.block_scaled import (
        dynamic_block_quant_dequant,
        ggml_q8_1_dequantize,
        ggml_q8_1_hp_dequantize,
        q8_1_rne_quant_dequant,
        quantize_native_activation,
    )

    if mode == "fp16_operands":
        return lhs.half().float()
    if mode in {"ggml_q8_1", "ggml_q8_1_fp32", "q8_0_rne_f32"}:
        return ggml_q8_1_dequantize(lhs, fp32=mode != "ggml_q8_1")
    if mode == "q8_1_rne_hp":
        return ggml_q8_1_hp_dequantize(lhs)
    if mode == "q8_1_rne":
        return q8_1_rne_quant_dequant(lhs)
    if mode.startswith("dynamic_fp8") or mode.startswith("reciprocal"):
        block = (rhs.attrs or {}).get("scale_block", (1, rhs.type.encoding.block_elements))
        return dynamic_block_quant_dequant(lhs, block_k=block[-1], mode=mode)
    return quantize_native_activation(lhs, mode)

@register_evaluator('math.mul')
def evaluate_mul(cls, node, arguments, context):
    return cls.lhs.read(arguments) * cls.rhs.read(arguments)


@register_evaluator('math.reduce_sum')
def evaluate_reduce_sum(cls, node, arguments, context):
    value = cls.value.read(arguments)
    source = tensor_of(context.types[cls.value.read(node.inputs)])
    packed = isinstance(source.dtype, VectorType)
    axes = tuple(normalize_axis(axis, source.rank) for axis in node.attrs["axes"])
    output = (value.float().sum(dim=axes, keepdim=node.attrs["keep_dims"]).to(value.dtype)
              if node.attrs["axes"] else value)
    lanes = tuple(node.attrs.get("output_lanes", ()))
    if not lanes:
        return output
    if not packed:
        return output.reshape(*output.shape[:-1], output.shape[-1] // prod(lanes), *lanes)
    groups = prod(lanes[:len(lanes) - len(source.dtype.lanes)])
    if lanes == source.dtype.lanes:
        return output
    rank = output.ndim - len(source.dtype.lanes)
    if rank == 0:
        return output.reshape(*lanes)
    return output.reshape(*output.shape[:rank - 1], output.shape[rank - 1] // groups, *lanes)


@register_evaluator('math.sigmoid')
def evaluate_sigmoid(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().sigmoid().to(value.dtype)


@register_evaluator('math.vectorized_binary')
def evaluate_vectorized_binary(cls, node, arguments, context):
    values = list(arguments)
    for index, name in enumerate(('lhs_pack', 'rhs_pack')):
        packing = node.attrs.get(name)
        if packing is not None:
            source = tensor_of(context.types[node.inputs[index]])
            if 'padding' in packing:
                shape = list(values[index].shape)
                for axis, pad in enumerate(packing['padding']['pad_end']):
                    shape[axis] += pad
                padded = values[index].new_full(shape, packing['padding']['pad_value'])
                padded[tuple(slice(0, extent) for extent in values[index].shape)] = values[index]
                values[index] = padded
            values[index] = pack_physical(values[index], source.rank, tuple(packing['lanes']),
                                          operand_pack_axes(packing, source.rank),
                                          source.dtype.lanes if isinstance(source.dtype, VectorType) else ())
    lhs, rhs = values
    value = lhs + rhs if node.attrs["binary_op"] == "add" else lhs * rhs
    output = node.attrs.get('result_unpack')
    if output is not None:
        working = tensor_of(cls.operand_representation(context.types[node.inputs[0]], 0, node.attrs))
        value = unpack_physical(value, working.rank, working.dtype.lanes, operand_pack_axes(output, working.rank))
        if 'shape' in output:
            value = value[tuple(slice(0, size) for size in output['shape'])].contiguous()
    return value


@register_evaluator('math.vectorized_unary')
def evaluate_vectorized_unary(cls, node, arguments, context):
    # Reuse the op-local scalar contract, including Sigmoid's FP32
    # computation followed by its declared BF16/FP32 output rounding.
    return cls.scalar_definitions[str(node.attrs["unary_op"])].evaluate(node, arguments, context)


@register_evaluator('math.silu')
def evaluate_silu(cls, node, arguments, context):
    value = cls.value.read(arguments)
    if value.is_cuda and context.torch.version.hip is None and node.attrs.get("math_mode") == "accurate":
        from flagmega.compiler.core.evaluator.math_ref.fp_emulation.activation import accurate_silu
        return accurate_silu(value)
    return context.torch.nn.functional.silu(value)


@register_evaluator('math.scale')
def evaluate_scale(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return (value.float() * float(node.attrs["scale"])).to(value.dtype)


@register_evaluator('math.signed_root_sigmoid')
def evaluate_signed_root_sigmoid(cls, node, arguments, context):
    value = cls.value.read(arguments)
    wide = value.float()
    signed_root = wide.sign() * wide.abs().clamp_min(node.attrs.get("floor_epsilon", 1e-6)).sqrt()
    return signed_root.sigmoid().to(value.dtype)


@register_evaluator('math.clamp')
def evaluate_clamp(cls, node, arguments, context):
    return arguments[0].clamp(min=node.attrs.get("minimum"), max=node.attrs.get("maximum"))
