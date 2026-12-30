# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateless multi-head scaled dot-product attention."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
    variadic_input_parameter,
)
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import is_tensor


@op_definition(
    "nn.scaled_dot_product_attention",
    namespace="nn",
    functional_name="scaled_dot_product_attention",
    display_name="NN.ScaledDotProductAttention",
)
class ScaledDotProductAttention(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    query = input_parameter(is_tensor())
    key = input_parameter(is_tensor())
    value = input_parameter(is_tensor())
    prefix_kv = variadic_input_parameter(is_tensor())
    scale = attribute_parameter(default=None)
    causal = attribute_parameter(default=False)
    precision = attribute_parameter(default="default")

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        causal = attrs["causal"]
        if type(causal) is not bool:
            raise IRSchemaError("nn.scaled_dot_product_attention causal must be bool.")
        scale = attrs.get("scale")
        if scale is None:
            attrs.pop("scale", None)
        else:
            if (
                isinstance(scale, bool)
                or not isinstance(scale, (int, float))
                or not isfinite(float(scale))
                or float(scale) <= 0
            ):
                raise IRSchemaError("nn.scaled_dot_product_attention scale must be a positive finite float.")
            attrs["scale"] = float(scale)
        precision = attrs.get("precision", "default")
        if precision == "default":
            attrs.pop("precision", None)
        elif precision != "fp8":
            raise IRSchemaError("nn.scaled_dot_product_attention precision must be 'default' or 'fp8'.")
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        if len(inputs) not in (3, 5, 6):
            raise IRSchemaError(
                "nn.scaled_dot_product_attention expects (q, k, v), (q, k, v, prefix_k, prefix_v), "
                "or (q, k, v, prefix_k, prefix_v, prefix_bounds)."
            )
        q_type = cls.query.type_of(inputs)
        k_type = cls.key.type_of(inputs)
        v_type = cls.value.type_of(inputs)
        all_types = [q_type, k_type, v_type]
        q, k, v = (tensor_of(value) for value in (q_type, k_type, v_type))
        floats = {DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32}
        if q.dtype not in floats or k.dtype != q.dtype or v.dtype != q.dtype:
            raise IRSchemaError("nn.scaled_dot_product_attention requires matching floating-point Q/K/V dtypes.")
        if q.rank != 3 or k.rank != 3 or v.rank != 3:
            raise IRSchemaError("nn.scaled_dot_product_attention requires rank-3 [seq, heads, dim] tensors.")
        q_heads, q_dim = q.shape[1], q.shape[2]
        k_seq, k_heads, k_dim = k.shape
        v_seq, v_heads, v_dim = v.shape
        if not (q_heads.is_fixed and q_dim.is_fixed and k_heads.is_fixed and k_dim.is_fixed
                and v_heads.is_fixed and v_dim.is_fixed):
            raise IRSchemaError("nn.scaled_dot_product_attention requires fixed head counts and head dimensions.")
        if k_seq != v_seq or k_heads != v_heads or q_dim != k_dim or q_dim != v_dim:
            raise IRSchemaError("nn.scaled_dot_product_attention Q/K/V shapes are incompatible.")
        if q_heads.fixed_value % k_heads.fixed_value != 0:
            raise IRSchemaError("nn.scaled_dot_product_attention query heads must be a multiple of KV heads.")
        if len(inputs) in (5, 6):
            pk_type = inputs[3].type
            pv_type = inputs[4].type
            all_types.extend((pk_type, pv_type))
            pk, pv = tensor_of(pk_type), tensor_of(pv_type)
            if pk.rank != 3 or pv.rank != 3 or pk.dtype != q.dtype or pv.dtype != q.dtype:
                raise IRSchemaError("nn.scaled_dot_product_attention prefix KV must be rank-3 matching Q dtype.")
            if pk.shape[0] != pv.shape[0] or pk.shape[1:] != (k_heads, k_dim) or pv.shape[1:] != (v_heads, v_dim):
                raise IRSchemaError("nn.scaled_dot_product_attention prefix KV shape is incompatible with K/V.")
        if len(inputs) == 6:
            bounds_type = inputs[5].type
            all_types.append(bounds_type)
            bounds = tensor_of(bounds_type)
            if (
                bounds.dtype != DType.INT32
                or bounds.rank != 1
                or not bounds.shape[0].is_fixed
                or bounds.shape[0].fixed_value != 2
            ):
                raise IRSchemaError("nn.scaled_dot_product_attention prefix_bounds must be int32[2].")
        logical = tensor_type(q.dtype, (q.shape[0], q_heads, v_dim), layout=q.layout)
        placement = placement_of(*all_types)
        if placement is None:
            return logical
        if not all(isinstance(value, DistributedType) and all_broadcast(value) for value in all_types):
            raise IRSchemaError("Distributed nn.scaled_dot_product_attention requires replicated Q/K/V.")
        return broadcast_type(logical, placement)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)), notes=("sdpa",))


__all__ = ["ScaledDotProductAttention"]
