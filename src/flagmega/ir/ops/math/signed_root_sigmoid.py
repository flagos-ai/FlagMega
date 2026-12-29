# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sigmoid of the signed square root with a configurable magnitude floor."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.ops.core import OpCost, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "math.signed_root_sigmoid",
    namespace="math",
    functional_name="signed_root_sigmoid",
    display_name="Math.SignedRootSigmoid",
)
class SignedRootSigmoid(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    vectorizable_semantic = True
    const_evaluable = True
    value = input_parameter(is_tensor())
    floor_epsilon = attribute_parameter(default=1e-6)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        epsilon = float(attrs["floor_epsilon"])
        if not isfinite(epsilon) or epsilon <= 0:
            raise IRSchemaError("SignedRootSigmoid floor_epsilon must be positive and finite.")
        if epsilon == 1e-6:
            attrs.pop("floor_epsilon")
        else:
            attrs["floor_epsilon"] = epsilon
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("SignedRootSigmoid requires scalar BF16/FP32 elements.")
        if isinstance(value, DistributedType) and value.partial is not None:
            raise IRSchemaError("SignedRootSigmoid requires materialized input.")
        return value

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("signed_root_sigmoid",))
