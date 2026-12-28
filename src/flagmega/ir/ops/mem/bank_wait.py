# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Synchronize asynchronous bank staging and materialize a typed indirect weight view."""

from __future__ import annotations

from collections.abc import Mapping

from flagmega.errors import IRSchemaError
from flagmega.ir.core.memory_effect import MemoryEffect
from flagmega.ir.core.model import effect, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.tensors.quantize import dense_tensor
from flagmega.ir.types import DType, QuantEncoding, QuantizedTensorType, StorageLayout, data_type, quant_encoding
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import is_ref

_PLANAR_EXPERT_LAYOUT = StorageLayout("planar_expert", alignment_bytes=128)


@op_definition("mem.bank_wait", namespace="mem", functional_name="bank_wait")
class BankWait(OpDefinition):
    standalone_task_domain = True
    token = input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    resolved_slots = input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    resident_bank = input_parameter(dense_tensor | is_ref(), memory_effect=MemoryEffect.READ)
    stage_buffer = input_parameter(dense_tensor, memory_effect=MemoryEffect.READ)
    logical_shape = attribute_parameter()
    logical_dtype = attribute_parameter()
    encoding = attribute_parameter(default=None)
    component = attribute_parameter(default=0)
    layer_id = attribute_parameter(default=0)
    bank_id = attribute_parameter(default="experts")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        shape = attrs["logical_shape"]
        if (not isinstance(shape, (tuple, list)) or len(shape) != 3
                or any(type(extent) is not int or extent <= 0 for extent in shape)):
            raise IRSchemaError("mem.bank_wait logical_shape must be a positive 3-tuple [experts, n, k].")
        dtype = data_type(attrs["logical_dtype"])
        encoding = attrs["encoding"]
        if encoding is not None:
            if isinstance(encoding, str):
                encoding = quant_encoding(encoding).to_data()
            elif isinstance(encoding, QuantEncoding):
                encoding = encoding.to_data()
            elif isinstance(encoding, Mapping):
                encoding = QuantEncoding.from_data(encoding).to_data()
            else:
                raise IRSchemaError("mem.bank_wait encoding must be a quantization encoding name or mapping.")
        if type(attrs["component"]) is not int or attrs["component"] < 0:
            raise IRSchemaError("mem.bank_wait component must be a non-negative integer.")
        if type(attrs["layer_id"]) is not int or attrs["layer_id"] < 0:
            raise IRSchemaError("mem.bank_wait layer_id must be a non-negative integer.")
        if not isinstance(attrs["bank_id"], str) or not attrs["bank_id"].strip():
            raise IRSchemaError("mem.bank_wait bank_id must be a non-empty string.")
        return {
            **attrs,
            "logical_shape": tuple(shape),
            "logical_dtype": dtype.value,
            "encoding": encoding,
        }

    @classmethod
    def infer_effect(cls, inputs, attrs):
        return effect("read", "bank_stage")

    @classmethod
    def infer_type(cls, inputs, attrs):
        token = tensor_of(cls.token.type_of(inputs))
        resolved = tensor_of(cls.resolved_slots.type_of(inputs))
        stage_buffer = tensor_of(cls.stage_buffer.type_of(inputs))
        if token.rank != 1 or token.dtype != DType.INT64:
            raise IRSchemaError("mem.bank_wait token must be a 1-D int64 staging token.")
        if resolved.rank != 2 or resolved.dtype != DType.INT64:
            raise IRSchemaError("mem.bank_wait resolved_slots must be an int64 tensor [tokens, routes].")
        if stage_buffer.rank != 1 or stage_buffer.dtype != DType.UINT8:
            raise IRSchemaError("mem.bank_wait stage_buffer must be a 1-D uint8 byte buffer.")
        logical_shape = tuple(attrs["logical_shape"])
        logical_dtype = data_type(attrs["logical_dtype"])
        if attrs["encoding"] is None:
            return tensor_type(logical_dtype, logical_shape)
        return QuantizedTensorType(
            logical_dtype,
            logical_shape,
            QuantEncoding.from_data(attrs["encoding"]),
            layout=_PLANAR_EXPERT_LAYOUT,
        )
