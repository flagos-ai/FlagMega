# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reference evaluation for math operators."""

from __future__ import annotations

from math import prod

from flagmega.errors import EvaluationError
from flagmega.ir.axis import normalize_axis
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops.math._block_scaled import block_scaled_linear
from flagmega.ir.ops.math.matmul import matmul_value
from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
from flagmega.ir.ops.tensors._k_major import unpack_k_major_weight
from flagmega.ir.ops.tensors.pack import pack_physical
from flagmega.ir.ops.tensors.unpack import unpack_physical
from flagmega.ir.types import VectorType


def evaluate_add(cls, node, arguments, context):
    return cls.lhs.read(arguments) + cls.rhs.read(arguments)


def evaluate_block_scaled_mat_mul(cls, node, arguments, context):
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


def evaluate_div(cls, node, arguments, context):
    return cls.lhs.read(arguments) / cls.rhs.read(arguments)


def evaluate_exp(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().exp().to(value.dtype)


def evaluate_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    rhs = cls.rhs.read(arguments)
    if node.attrs.get("round_product"):
        return (lhs * rhs.to(lhs.dtype)).float().sum(dim=1).to(lhs.dtype).unsqueeze(0)
    if node.attrs["transpose_a"]:
        lhs = lhs.transpose(-2, -1)
    if node.attrs["transpose_b"]:
        rhs = rhs.transpose(-2, -1)
    return matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                        reduction_order=node.attrs.get("reduction_order"))


def evaluate_mul(cls, node, arguments, context):
    return cls.lhs.read(arguments) * cls.rhs.read(arguments)


def evaluate_packed_block_scaled_mat_mul(cls, node, arguments, context):
    weight = cls.weight.read(arguments)
    logical_weight = weight.reshape(weight.shape[0], -1)
    dtype = tensor_of(node.type).dtype
    output = block_scaled_linear(
        cls.value.read(arguments),
        logical_weight,
        cls.weight_scale.read(arguments),
        block_n=int(cls.weight_block_n.read(arguments, node.attrs)),
        block_k=int(cls.weight_block_k.read(arguments, node.attrs)),
        output_dtype=context.torch_dtype(dtype.elem_type if isinstance(dtype, VectorType) else dtype),
        activation_quantization=node.attrs.get("activation_quantization", "dynamic_fp8"),
        weight_dequant_dtype=node.attrs.get("weight_dequant_dtype"),
    )
    lanes = tuple(node.attrs.get("output_lanes", ()))
    return output.reshape(output.shape[0], output.shape[1] // prod(lanes), *lanes)


def evaluate_packed_dense_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    packed = cls.weight.read(arguments)
    weight = unpack_k_major_weight(
        packed,
        str(node.attrs["packed_layout"]),
        node.attrs.get("logical_n"),
    )
    return matmul_value(lhs, weight.transpose(-2, -1), node.attrs.get("output_data_type"), context,
                          reduction_order=node.attrs.get("reduction_order"))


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


def evaluate_sigmoid(cls, node, arguments, context):
    value = cls.value.read(arguments)
    return value.float().sigmoid().to(value.dtype)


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


def evaluate_vectorized_mat_mul(cls, node, arguments, context):
    lhs = cls.lhs.read(arguments)
    rhs = cls.rhs.read(arguments)
    lhs_type = tensor_of(context.types[cls.lhs.read(node.inputs)])
    rhs_type = tensor_of(context.types[cls.rhs.read(node.inputs)])
    if isinstance(lhs_type.dtype, VectorType):
        lhs = unpack_physical(lhs, lhs_type.rank, lhs_type.dtype.lanes, tuple(node.attrs["lhs_axes"]))
    if isinstance(rhs_type.dtype, VectorType):
        rhs = unpack_physical(rhs, rhs_type.rank, rhs_type.dtype.lanes, tuple(node.attrs["rhs_axes"]))
    if node.attrs["transpose_a"]:
        lhs = lhs.transpose(-2, -1)
    if node.attrs["transpose_b"]:
        rhs = rhs.transpose(-2, -1)
    result = matmul_value(lhs, rhs, node.attrs.get("output_data_type"), context,
                          reduction_order=node.attrs.get("reduction_order"))
    lanes = tuple(node.attrs["output_lanes"])
    return result if not lanes else pack_physical(result, 2, lanes, tuple(node.attrs["output_axes"]))


def evaluate_vectorized_unary(cls, node, arguments, context):
    # Reuse the op-local scalar contract, including Sigmoid's FP32
    # computation followed by its declared BF16/FP32 output rounding.
    return cls.scalar_definitions[str(node.attrs["unary_op"])].evaluate(node, arguments, context)


HANDLERS = {
    "math.add": evaluate_add,
    "math.block_scaled_matmul": evaluate_block_scaled_mat_mul,
    "math.div": evaluate_div,
    "math.exp": evaluate_exp,
    "math.matmul": evaluate_mat_mul,
    "math.mul": evaluate_mul,
    "math.packed_block_scaled_matmul": evaluate_packed_block_scaled_mat_mul,
    "math.packed_dense_matmul": evaluate_packed_dense_mat_mul,
    "math.reduce_sum": evaluate_reduce_sum,
    "math.sigmoid": evaluate_sigmoid,
    "math.vectorized_binary": evaluate_vectorized_binary,
    "math.vectorized_matmul": evaluate_vectorized_mat_mul,
    "math.vectorized_unary": evaluate_vectorized_unary,
}
