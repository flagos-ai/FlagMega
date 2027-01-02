# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fused LayerNorm semantic op, decomposed before optimization like nncase."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
)
from flagmega.ir.ops.nn.norm.norm_common import is_float_dtype, normalize_axis
from flagmega.ir.types.data_type import DType
from flagmega.ir.types.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.types.distributed_type import SBPBroadCast
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.layer_norm",
    namespace="nn",
    functional_name="layer_norm",
    display_name="NN.LayerNorm",
)
class LayerNorm(OpDefinition):
    distribution_strategy = "broadcast"
    value = input_parameter(is_tensor(), name="input")
    scale = input_parameter(is_tensor())
    bias = input_parameter(is_tensor())
    axis = attribute_parameter()
    epsilon = attribute_parameter()
    use_mean = attribute_parameter(default=True)
    round_before_scale = attribute_parameter(default=False)
    variance_mode = attribute_parameter(default="moments")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        if type(attrs["axis"]) is not int or float(attrs["epsilon"]) <= 0:
            raise IRSchemaError("LayerNorm requires an integer axis and positive epsilon.")
        mode = attrs["variance_mode"]
        if mode == "moments":
            attrs.pop("variance_mode")
        elif mode != "centered" or not attrs["use_mean"]:
            raise IRSchemaError("Centered LayerNorm variance requires mean subtraction.")
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        types = tuple(node.type for node in inputs)
        value, scale, bias = map(tensor_of, types)
        axis = normalize_axis(attrs["axis"], value.rank)
        if not all(is_float_dtype(item.dtype) for item in (value, scale, bias)):
            raise IRSchemaError("LayerNorm requires floating-point operands.")
        if attrs.get("variance_mode") == "centered" and any(
            item.dtype != DType.FLOAT32 for item in (value, scale, bias)
        ):
            raise IRSchemaError("Centered LayerNorm currently requires scalar FP32 operands.")
        if scale.shape != value.shape[axis:] or bias.shape != scale.shape:
            raise IRSchemaError("LayerNorm scale and bias must match the normalized suffix.")
        if placement_of(*types) is not None and (
            not all(isinstance(item, DistributedType) and item.partial is None for item in types)
            or not all(isinstance(policy, SBPBroadCast) for policy in types[0].axis_policies[axis:])
            or not all(all_broadcast(item) for item in types[1:])
        ):
            raise IRSchemaError("LayerNorm requires a complete local reduction and broadcast parameters.")
        return types[0]

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        del node
        return OpCost(notes=("decompose-to-norm-stats-apply",))


__all__ = ["LayerNorm"]
