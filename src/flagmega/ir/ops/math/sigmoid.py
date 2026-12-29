# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sigmoid with FP32 computation and a declared output dtype boundary."""

from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_unary
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.sigmoid", namespace="math", functional_name="sigmoid", display_name="Math.Sigmoid")
@pointwise_unary(flops=None, dtypes={DType.BFLOAT16, DType.FLOAT32}, notes=("sigmoid",))
class Sigmoid(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    vectorizable_semantic = True
    const_evaluable = True
    value = input_parameter(is_tensor())
