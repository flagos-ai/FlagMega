# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Resolve indexed bank hits and emit a cold-miss staging plan."""

from __future__ import annotations

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import TupleType, effect, tensor_type
from flagmega.ir.core.node import PURE
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_ref


@op_definition("mem.bank_resolve", namespace="mem", functional_name="bank_resolve")
class BankResolve(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    cross_device_domain = True
    bank_offsets = input_parameter(dense_tensor | is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    indices = input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    layer_desc = input_parameter(dense_tensor | is_ref(), memory_effect=MemoryEffect.READ)
    dynamic_layer = variadic_input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    layer_id = attribute_parameter(default=None)
    bank_id = attribute_parameter(default="experts")
    num_experts = attribute_parameter()
    top_k = attribute_parameter()
    cache_enabled = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        layer_id = attrs["layer_id"]
        num_experts = attrs["num_experts"]
        top_k = attrs["top_k"]
        if layer_id is not None and (type(layer_id) is not int or layer_id < 0):
            raise IRSchemaError("mem.bank_resolve layer_id must be a non-negative integer or None.")
        if type(num_experts) is not int or num_experts <= 0:
            raise IRSchemaError("mem.bank_resolve num_experts must be a positive integer.")
        if type(top_k) is not int or not 0 < top_k <= num_experts:
            raise IRSchemaError("mem.bank_resolve top_k must be in (0, num_experts].")
        if not isinstance(attrs["bank_id"], str) or not attrs["bank_id"].strip():
            raise IRSchemaError("mem.bank_resolve bank_id must be a non-empty string.")
        if type(attrs["cache_enabled"]) is not bool:
            raise IRSchemaError("mem.bank_resolve cache_enabled must be boolean.")
        return attrs

    @classmethod
    def infer_effect(cls, inputs, attrs):
        if attrs.get("cache_enabled"):
            return effect("read_write", "bank_cache")
        return PURE

    @classmethod
    def infer_type(cls, inputs, attrs):
        indices = tensor_of(cls.indices.type_of(inputs))
        if indices.rank != 2 or indices.dtype not in (DType.INT32, DType.INT64):
            raise IRSchemaError("mem.bank_resolve indices must be an integer tensor [tokens, routes].")
        extra = inputs[3:]
        if len(extra) > 1 or (attrs.get("layer_id") is None) != (len(extra) == 1):
            raise IRSchemaError(
                "mem.bank_resolve requires either a static layer_id attr or a single scalar layer_id input."
            )
        if extra:
            layer_t = tensor_of(extra[0].type)
            if layer_t.rank != 0 or layer_t.dtype not in (DType.INT32, DType.INT64):
                raise IRSchemaError("mem.bank_resolve dynamic layer_id input must be a scalar integer tensor.")
        return TupleType((
            tensor_type(DType.INT64, indices.shape),
            tensor_type(DType.INT64, indices.shape),
        ))
