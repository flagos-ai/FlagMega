# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Initiate asynchronous cold-bank slot staging into a device staging buffer."""

from __future__ import annotations

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import effect, tensor_type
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

_STAGE_MODES = frozenset({"auto", "device_zero_copy", "async_copy_stream"})


@op_definition("mem.bank_stage_async", namespace="mem", functional_name="bank_stage_async")
class BankStageAsync(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    cross_device_domain = True
    execution_queue_kind = "copy"
    cold_bank = input_parameter(dense_tensor | is_ref(), memory_effect=MemoryEffect.READ)
    miss_plan = input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    cache_targets = variadic_input_parameter(dense_tensor | is_ref(), memory_effect=MemoryEffect.READ_WRITE)
    layer_id = attribute_parameter(default=None)
    bank_id = attribute_parameter(default="experts")
    stage_bytes = attribute_parameter()
    mode = attribute_parameter(default="auto")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if attrs["layer_id"] is not None and (type(attrs["layer_id"]) is not int or attrs["layer_id"] < 0):
            raise IRSchemaError("mem.bank_stage_async layer_id must be a non-negative integer or None.")
        if not isinstance(attrs["bank_id"], str) or not attrs["bank_id"].strip():
            raise IRSchemaError("mem.bank_stage_async bank_id must be a non-empty string.")
        if type(attrs["stage_bytes"]) is not int or attrs["stage_bytes"] <= 0:
            raise IRSchemaError("mem.bank_stage_async stage_bytes must be a positive integer.")
        if attrs["mode"] not in _STAGE_MODES:
            raise IRSchemaError(f"mem.bank_stage_async mode must be one of {sorted(_STAGE_MODES)}.")
        return attrs

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read_write", "bank_stage")

    @classmethod
    def infer_type(cls, inputs, attrs):
        miss_plan = tensor_of(cls.miss_plan.type_of(inputs))
        if miss_plan.rank != 2 or miss_plan.dtype not in (DType.INT32, DType.INT64):
            raise IRSchemaError("mem.bank_stage_async miss_plan must be an integer tensor [tokens, routes].")
        return tensor_type(DType.UINT8, (attrs["stage_bytes"],))
