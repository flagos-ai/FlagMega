# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Reduce routed expert outputs with FP32 accumulation."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import tensor_type
from flagmega.ir.ops.core import OpDefinition, input_parameter, op_definition
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType

_FLOATS = {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}


@op_definition("nn.moe_combine", namespace="nn", functional_name="moe_combine")
class MoeCombine(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    values = input_parameter(dense_tensor)
    weights = input_parameter(dense_tensor)

    @classmethod
    def infer_type(cls, inputs, attrs):
        values = cls.values.type_of(inputs)
        weights = cls.weights.type_of(inputs)
        if values.rank != 3 or values.dtype not in _FLOATS or weights.dtype not in _FLOATS:
            raise IRSchemaError(
                "MoE combine requires floating-point values [tokens, routes, features] and route weights."
            )
        if values.shape[:2] != weights.shape:
            raise IRSchemaError("MoE combine weights must match the token and route dimensions.")
        return tensor_type(values.dtype, (values.shape[0], values.shape[2]))
