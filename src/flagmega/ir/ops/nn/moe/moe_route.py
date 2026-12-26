# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Select and weight experts with FP32 router arithmetic."""

import math

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TupleType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType


@op_definition("nn.moe_route", namespace="nn", functional_name="moe_route")
class MoeRoute(OpDefinition):
    logits = input_parameter(dense_tensor)
    topk = attribute_parameter()
    group_count = attribute_parameter(default=1)
    topk_group = attribute_parameter(default=None)
    score_fn = attribute_parameter(default="softmax")
    normalize = attribute_parameter(default=True)
    weight_scale = attribute_parameter(default=1.0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        groups = attrs["group_count"]
        keep = groups if attrs["topk_group"] is None else attrs["topk_group"]
        if any(type(value) is not int or value <= 0 for value in (attrs["topk"], groups, keep)) or keep > groups:
            raise IRSchemaError("Router topk and group sizes must be positive with topk_group <= group_count.")
        if attrs["score_fn"] not in {"softmax", "sigmoid", "identity"} or type(attrs["normalize"]) is not bool:
            raise IRSchemaError("Invalid router scoring or normalization contract.")
        scale = attrs["weight_scale"]
        if type(scale) not in (int, float) or not math.isfinite(scale):
            raise IRSchemaError("Router weight_scale must be finite.")
        return {**attrs, "topk_group": keep, "weight_scale": float(scale)}

    @classmethod
    def infer_type(cls, inputs, attrs):
        logits = cls.logits.type_of(inputs)
        if logits.rank != 2 or logits.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("MoE routing expects floating-point logits [tokens, experts].")
        experts = logits.shape[-1]
        groups = attrs["group_count"]
        if not experts.is_fixed or experts.fixed_value % groups:
            raise IRSchemaError("The fixed expert count must divide evenly into routing groups.")
        if attrs["topk"] > experts.fixed_value // groups * attrs["topk_group"]:
            raise IRSchemaError("Router topk exceeds the number of eligible experts.")
        shape = (logits.shape[0], attrs["topk"])
        return TupleType((tensor_type(DType.INT32, shape), tensor_type(DType.FLOAT32, shape)))
