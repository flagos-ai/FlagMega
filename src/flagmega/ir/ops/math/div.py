# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise division; broadcasting is explicit IR."""

from flagmega.ir.ops.core import input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_binary
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.div", namespace="math", functional_name="div", display_name="Math.Div")
@pointwise_binary(
    flops=None, dtypes={DType.BFLOAT16, DType.FLOAT32}, notes=("elementwise-divide",), dense_f32_broadcast=True
)
class Div(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    vectorizable_semantic = True
    const_evaluable = True
    lhs = input_parameter(is_tensor())
    rhs = input_parameter(is_tensor())
