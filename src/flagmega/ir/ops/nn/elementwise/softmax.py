# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Softmax on a materialized axis, accumulating in FP32."""

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import SBP, DistributedType
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import DType
from flagmega.ir.types.axis import normalize_axis
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("nn.softmax", namespace="nn", functional_name="softmax", display_name="NN.Softmax")
class Softmax(OpDefinition):
    distribution_strategy = "type_inference"
    const_evaluable = True
    value = input_parameter(is_tensor())
    axis = attribute_parameter(default=-1)
    causal = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if isinstance(attrs["axis"], bool) or not isinstance(attrs["axis"], int):
            raise IRSchemaError("Softmax axis must be an integer.")
        if type(attrs["causal"]) is not bool:
            raise IRSchemaError("Softmax causal must be boolean.")
        if not attrs["causal"]:
            attrs.pop("causal")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value = tensor_of(source)
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("Softmax requires scalar BF16/FP32 elements.")
        axis = normalize_axis(attrs["axis"], value.rank)
        if attrs.get("causal") and (value.rank != 2 or axis != 1 or value.shape[0] != value.shape[1]):
            raise IRSchemaError("Causal softmax requires a square matrix over the last axis.")
        if isinstance(source, DistributedType) and (source.partial is not None
                                                    or source.axis_policies[axis] != SBP.broadcast()):
            raise IRSchemaError("Softmax requires a materialized broadcast reduction axis.")
        return source

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("softmax-fp32-reduction", ))
