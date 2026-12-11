# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode-one FP32 router projection with the materialized product association."""

from flagmega.ir.ops.math._matmul_cost import projection_cost_factors
from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, placement_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import logical_type, tensor_type
from flagmega.ir.ops.core import OpDefinition, input_parameter, op_definition
from flagmega.ir.type_pattern import is_tensor


HIDDEN_SIZE = 2048
EXPERTS = 256
# SM120 loads two consecutive FP32 elements per lane to reproduce the r000 tree.
INPUT_ALIGNMENT = 8
ACTIVATION_TYPE = tensor_type("float32", (1, HIDDEN_SIZE))
WEIGHTS_TYPE = tensor_type("float32", (EXPERTS, HIDDEN_SIZE))
RESULT_TYPE = tensor_type("float32", (1, EXPERTS))


@op_definition("nn.fp32_router_logits", namespace="nn", functional_name="fp32_router_logits")
class Fp32RouterLogits(OpDefinition):
    """Project one normalized activation into 256 independent FP32 logits."""

    activation = input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)
    weights = input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        return projection_cost_factors(inputs, return_type, is_fp32_strict=True)

    @classmethod
    def infer_type(cls, inputs, attrs):
        activation = cls.activation.type_of(inputs)
        weights = cls.weights.type_of(inputs)
        if logical_type(activation) != ACTIVATION_TYPE or logical_type(weights) != WEIGHTS_TYPE:
            raise IRSchemaError(
                "FP32 router logits require contiguous float32[1,2048] activation "
                "and float32[256,2048] weights."
            )
        placement = placement_of(activation, weights)
        if placement is None:
            return RESULT_TYPE
        if any(count != 1 for count in placement.hierarchy) or not all(
            all_broadcast(value) for value in (activation, weights)
        ):
            raise IRSchemaError("FP32 router logits require one complete buffer owner.")
        return broadcast_ir_type(RESULT_TYPE, placement)
