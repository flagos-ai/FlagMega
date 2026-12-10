# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independently normalize the two NextN inputs and pack them in Q8_1 order."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import broadcast_ir_type, tensor_of
from flagmega.ir.model import DistributedType, tensor_type
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._iq4_q8 import Q8Contract, bind_q8_attributes
from flagmega.ir.ops.nn.add_rms_norm_q8_prepare import (
    SCALES, WIDTH, activation_rows, complete_operands, normalized_bf16, q8_effect,
)
from flagmega.ir.type_pattern import is_tensor


def dual_q8_type(rows):
    return tensor_type("uint8", (rows, 2 * WIDTH // 32, 36))


@op_definition("nn.dual_rms_norm_q8_prepare", namespace="nn", functional_name="dual_rms_norm_q8_prepare",
               display_name="NN.DualRMSNormQ8Prepare")
@bind_q8_attributes
class DualRMSNormQ8Prepare(Q8Contract):
    supports_broadcast_lifting = False
    left = input_parameter(is_tensor())
    left_scale = input_parameter(is_tensor())
    right = input_parameter(is_tensor())
    right_scale = input_parameter(is_tensor())
    epsilon = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        epsilon = float(attrs["epsilon"])
        if (attrs["logical_k"], attrs["source_dtype"]) != (2 * WIDTH, "bfloat16"):
            raise IRSchemaError("Dual RMSNorm Q8 requires two BF16 inputs of width 5120.")
        if not isfinite(epsilon) or epsilon <= 0:
            raise IRSchemaError("Dual RMSNorm Q8 requires finite positive epsilon.")
        return {**attrs, "epsilon": epsilon}

    @classmethod
    def infer_type(cls, inputs, attrs):
        left, left_scale, right, right_scale = (node.type for node in inputs)
        rows = activation_rows(left)
        if (rows is None or activation_rows(right) != rows or tensor_of(left_scale) not in SCALES
                or tensor_of(right_scale) not in SCALES or not complete_operands(left, left_scale, right, right_scale)):
            raise IRSchemaError("Dual RMSNorm Q8 requires matching BF16 rows and complete FP32 scales.")
        packed = dual_q8_type(rows)
        return broadcast_ir_type(packed, left.placement) if isinstance(left, DistributedType) else packed

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return q8_effect(attrs)

    @classmethod
    def evaluate(cls, node, arguments, context):
        import torch

        from flagmega.evaluator.iq4_q8 import evaluate_prepare

        left, left_scale, right, right_scale = arguments
        epsilon = node.attrs["epsilon"]

        def normalize(value, scale):
            stats = value.reshape(-1, WIDTH).float().square().sum(dim=1)
            return normalized_bf16(value, stats, scale, epsilon)

        return evaluate_prepare(node, torch.cat((normalize(left, left_scale), normalize(right, right_scale)), dim=1),
                                context)
