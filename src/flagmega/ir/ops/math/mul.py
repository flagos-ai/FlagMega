# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Math.Mul definition and its local behaviors."""


from flagmega.ir.ops.core import (
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_binary
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.mul", namespace="math", functional_name="mul", display_name="Math.Mul")
@pointwise_binary(dense_f32_broadcast=True)
class Mul(SameTypePointwiseOp):
    vectorizable_semantic = True
    const_evaluable = True
    lhs = input_parameter(is_tensor())
    rhs = input_parameter(is_tensor())
