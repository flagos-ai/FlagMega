# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantize and dequantize at explicit logical tensor boundaries."""

from collections.abc import Mapping

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import TensorType, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.types.data_type import DType, data_type
from flagmega.ir.types.quantized_type import QuantEncoding, QuantizedTensorType, quant_encoding
from flagmega.ir.types.type_pattern import is_type

dense_tensor = is_type(lambda value: isinstance(value, TensorType), "dense tensor")
quantized_tensor = is_type(lambda value: isinstance(value, QuantizedTensorType), "quantized tensor")


@op_definition("tensors.quantize", namespace="tensors", functional_name="quantize")
class Quantize(OpDefinition):
    value = input_parameter(dense_tensor)
    encoding = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        encoding = super().normalize_attrs(attributes)["encoding"]
        if isinstance(encoding, str):
            encoding = quant_encoding(encoding)
        if isinstance(encoding, Mapping):
            encoding = QuantEncoding.from_data(encoding)
        if not isinstance(encoding, QuantEncoding):
            raise IRSchemaError("Quantize requires a named or typed quantization encoding.")
        return {"encoding": encoding.to_data()}

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        return QuantizedTensorType(source.dtype, source.shape, QuantEncoding.from_data(attrs["encoding"]))


@op_definition("tensors.dequantize", namespace="tensors", functional_name="dequantize")
class Dequantize(OpDefinition):
    value = input_parameter(quantized_tensor)
    dtype = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes):
        dtype = super().normalize_attrs(attributes)["dtype"]
        if dtype is None:
            return {}
        dtype = data_type(dtype)
        if dtype not in (DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32, DType.FLOAT8_E4M3FN):
            raise IRSchemaError("Dequantize requires a scalar floating-point result dtype.")
        return {"dtype": dtype.value}

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        return tensor_type(attrs.get("dtype", source.logical_dtype), source.shape)
