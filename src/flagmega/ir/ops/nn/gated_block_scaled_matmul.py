# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""An IQ4_XS projection with four independently scaled output segments."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.model import DistributedType, SBP, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math.block_scaled_matmul import BlockScaledMatMul
from flagmega.ir.type_pattern import has_rank, is_tensor
from flagmega.ir.types import DType


@op_definition("nn.gated_block_scaled_matmul", namespace="nn", functional_name="gated_block_scaled_matmul",
               display_name="NN.GatedBlockScaledMatMul")
class GatedBlockScaledMatMul(OpDefinition):
    """Return four contiguous gate-scaled copies of the FP32 projection."""

    value = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(2))
    weight_scale = input_parameter(is_tensor() & has_rank(2))
    gate = input_parameter(is_tensor() & has_rank(2))
    weight_block_n = attribute_parameter(default=1)
    weight_block_k = attribute_parameter(default=256)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_data_type = attribute_parameter(default=None)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = BlockScaledMatMul.normalize_attrs(super().normalize_attrs(attributes))
        return BlockScaledMatMul.ir_attrs(attrs)

    @classmethod
    def cost(cls, node):
        return BlockScaledMatMul.cost(node)

    @classmethod
    def infer_type(cls, inputs, attrs):
        projected = BlockScaledMatMul.infer_type(inputs[:3], attrs)
        value = tensor_of(inputs[0].type)
        output = tensor_of(projected)
        gate_type = inputs[3].type
        gate = tensor_of(gate_type)
        if (attrs.get("weight_encoding") != "IQ4_XS" or attrs["weight_block_n"] != 1
                or attrs["weight_block_k"] != 256 or attrs.get("activation_quantization") != "ggml_q8_1_fp32"
                or value.dtype != DType.FLOAT32 or output.dtype != DType.FLOAT32
                or gate.dtype != DType.FLOAT32 or gate.shape != tensor_type(DType.FLOAT32, (value.shape[0], 4)).shape):
            raise IRSchemaError("GatedBlockScaledMatMul requires an FP32 IQ4_XS/Q8_1 projection and four FP32 gates.")
        result = tensor_type(output.dtype, (output.shape[0], output.shape[1] * 4))
        placement = placement_of(projected, gate_type)
        if placement is None:
            return result
        if not all(isinstance(t, DistributedType) and all_broadcast(t) for t in (projected, gate_type)):
            raise IRSchemaError("GatedBlockScaledMatMul requires replicated operands.")
        return DistributedType(result, (SBP.broadcast(), SBP.broadcast()), placement)

    @classmethod
    def evaluate(cls, node, arguments, context):
        projection = BlockScaledMatMul.evaluate(node, arguments[:3], context)
        gate = arguments[3]
        return (projection[:, None, :] * gate[:, :, None]).flatten(1)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        np = context.numpy
        value, weight, _, gate = arguments
        projected = project_iq4_xs_q8_1_numpy(value, weight, np)
        return (projected[:, None, :] * gate[:, :, None]).reshape(value.shape[0], -1)


def project_iq4_xs_q8_1_numpy(value, weight, np):
    blocks = weight.reshape(weight.shape[0], -1, 136)
    group = np.arange(8)
    low = (blocks[..., 4 + group // 2] >> (4 * (group % 2))) & 15
    header = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    high = (header[..., None] >> (2 * group)) & 3
    scales = ((low | (high << 4)) - 32).astype(np.float32)
    delta = blocks[..., :2].copy().view("<f2").astype(np.float32)
    packed = blocks[..., 8:].reshape(*blocks.shape[:2], 8, 16)
    codes = np.concatenate((packed & 15, packed >> 4), axis=-1)
    table = np.array([-127, -104, -83, -65, -49, -35, -22, -10,
                      1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
    decoded = ((delta * scales)[..., None] * table[codes]).reshape(weight.shape[0], -1)

    lanes = value.reshape(value.shape[0], -1, 32)
    maximum = np.max(np.abs(lanes), axis=-1, keepdims=True)
    inverse = 127.0 / np.where(maximum > 0, maximum, 1.0)
    normalized = lanes * inverse
    magnitude = np.abs(normalized)
    integer = np.floor(magnitude)
    quantized = np.copysign(integer + (magnitude - integer >= 0.5), normalized)
    operand = quantized * np.where(maximum > 0, 1.0 / inverse, 0.0)
    return operand.reshape(value.shape) @ decoded.T
