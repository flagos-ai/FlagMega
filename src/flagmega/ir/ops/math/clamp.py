# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise scalar bounds."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.ops.core import attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.pointwise import SameTypePointwiseOp, pointwise_unary
from flagmega.ir.types.type_pattern import is_tensor


@op_definition("math.clamp", namespace="math", functional_name="clamp")
@pointwise_unary(flops=2)
class Clamp(SameTypePointwiseOp):
    distribution_strategy = "type_inference"
    const_evaluable = True
    value = input_parameter(is_tensor())
    minimum = attribute_parameter(default=None)
    maximum = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        lo, hi = attrs["minimum"], attrs["maximum"]
        if lo is None and hi is None or any(
            bound is not None and (type(bound) not in (float, int) or not isfinite(bound))
            for bound in (lo, hi)
        ) or lo is not None and hi is not None and lo > hi:
            raise IRSchemaError("Clamp requires finite ordered bounds.")
        return {key: value for key, value in attrs.items() if value is not None}
