# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise exponential with FP32 computation and a declared output boundary."""

from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_unary
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.exp", namespace="math", functional_name="exp", display_name="Math.Exp")
@pointwise_unary(flops=None, dtypes={DType.BFLOAT16, DType.FLOAT32}, notes=("exp",))
class Exp(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    const_evaluable = True
    value = input_parameter(is_tensor())
