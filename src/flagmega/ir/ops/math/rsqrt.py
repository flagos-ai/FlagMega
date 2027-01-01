# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise reciprocal square root computed in FP32."""

from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_unary
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.rsqrt", namespace="math", functional_name="rsqrt", display_name="Math.Rsqrt")
@pointwise_unary(flops=None, dtypes={DType.BFLOAT16, DType.FLOAT32}, notes=("rsqrt",))
class Rsqrt(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    const_evaluable = True
    value = input_parameter(is_tensor())
