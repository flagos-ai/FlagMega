# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Math.Silu definition and its local behaviors."""


from flagmega.errors import IRSchemaError
from flagmega.ir.ops.core import (
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_unary
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.silu", namespace="math", functional_name="silu", display_name="Math.Silu")
@pointwise_unary(flops=4)
class Silu(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    vectorizable_semantic = True
    const_evaluable = True
    value = input_parameter(is_tensor())
    math_mode = attribute_parameter(default="fast")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = attrs["math_mode"]
        if mode not in {"fast", "accurate"}:
            raise IRSchemaError("Silu math_mode must be 'fast' or 'accurate'.")
        return {"math_mode": mode} if mode != "fast" else {}
