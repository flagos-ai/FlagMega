# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantize and dequantize at explicit logical tensor boundaries."""

from collections.abc import Mapping

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, TensorType, tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.types.data_type import DType, data_type
from flagmega.ir.types.distributed_inference import all_broadcast, tensor_of
from flagmega.ir.types.quantized_type import QuantEncoding, QuantizedTensorType, quant_encoding
from flagmega.ir.types.type_pattern import is_tensor, is_type

dense_tensor = is_type(
    lambda value: isinstance(value, TensorType)
    or (isinstance(value, DistributedType) and isinstance(value.tensor, TensorType)),
    "dense tensor",
)
quantized_tensor = is_type(lambda value: isinstance(value, QuantizedTensorType), "quantized tensor")


@op_definition("tensors.quantize", namespace="tensors", functional_name="quantize")
class Quantize(OpDefinition):
    distribution_strategy = "broadcast"
    value = input_parameter(is_tensor())
    scales = variadic_input_parameter(dense_tensor)
    encoding = attribute_parameter()
    logical_dtype = attribute_parameter(default=None)
    logical_width = attribute_parameter(default=None)
    native_encoding = attribute_parameter(default=None)
    scale_block = attribute_parameter(default=None)
    dequant_dtype = attribute_parameter(default=None)
    global_scale = attribute_parameter(default=1.0)
    const_evaluable = True
    supports_broadcast_lifting = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        encoding = attrs["encoding"]
        if isinstance(encoding, str):
            encoding = quant_encoding(encoding)
        if isinstance(encoding, Mapping):
            encoding = QuantEncoding.from_data(encoding)
        if not isinstance(encoding, QuantEncoding):
            raise IRSchemaError("Quantize requires a named or typed quantization encoding.")
        normalized = {"encoding": encoding.to_data()}
        if attrs["logical_width"] is None:
            if any(attrs[key] is not None for key in ("logical_dtype", "native_encoding", "scale_block",
                                                      "dequant_dtype")) or attrs["global_scale"] != 1:
                raise IRSchemaError("Pre-encoded quantization options require a logical width.")
            return normalized
        if type(attrs["logical_width"]) is not int or attrs["logical_width"] <= 0:
            raise IRSchemaError("Quantized logical width must be a positive integer.")
        normalized.update(logical_width=attrs["logical_width"], logical_dtype=data_type(attrs["logical_dtype"]).value)
        if attrs["native_encoding"] is not None:
            from flagmega.ir.formats.quantized import BLOCK_BYTES

            if attrs["native_encoding"] not in BLOCK_BYTES or attrs["scale_block"] is not None:
                raise IRSchemaError("Native quantization uses its embedded scale blocks.")
            native = attrs["native_encoding"]
            logical_encoding = "q4_0" if native == "Q4_0X8" else native.lower()
            if encoding.name != logical_encoding:
                raise IRSchemaError("Native weight blocks must match the logical quantization encoding.")
            normalized["native_encoding"] = attrs["native_encoding"]
        else:
            block = attrs["scale_block"]
            if not isinstance(block, (tuple, list)) or len(block) != 2 or any(
                type(extent) is not int or extent <= 0 for extent in block
            ):
                raise IRSchemaError("Scaled codes require positive block dimensions.")
            normalized["scale_block"] = tuple(block)
            if attrs["dequant_dtype"] is not None:
                normalized["dequant_dtype"] = data_type(attrs["dequant_dtype"]).value
            normalized["global_scale"] = float(attrs["global_scale"])
        return normalized

    @classmethod
    def infer_type(cls, inputs, attrs):
        raw_value = cls.value.type_of(inputs)
        source = tensor_of(raw_value)
        encoding = QuantEncoding.from_data(attrs["encoding"])
        if "logical_width" not in attrs:
            if len(inputs) != 1:
                raise IRSchemaError("Quantizing dense values does not take a scale tensor.")
            placement = None
            if isinstance(raw_value, DistributedType):
                if not all_broadcast(raw_value):
                    raise IRSchemaError("Dynamic quantization requires a broadcast distributed tensor.")
                placement = raw_value.placement
            return QuantizedTensorType(source.dtype, source.shape, encoding, placement=placement)
        if source.rank < 2 or len(inputs) not in ({1} if "native_encoding" in attrs else {2, 3}):
            raise IRSchemaError("Pre-encoded quantization requires packed rows and any external scales.")
        width = attrs["logical_width"]
        if "native_encoding" in attrs:
            from flagmega.ir.formats.quantized import BLOCK_BYTES, block_elements

            native = attrs["native_encoding"]
            blocks, tail = divmod(width, block_elements(native))
            if source.dtype != DType.UINT8 or tail or source.shape[-1].value != blocks * BLOCK_BYTES[native]:
                raise IRSchemaError("Native weight rows must contain the declared quantization blocks.")
        else:
            block_n, block_k = attrs["scale_block"]
            row_count = source.shape[-2].value
            scales = tensor_of(inputs[1].type)
            expected = tensor_type(scales.dtype, (*source.shape[:-2], -(-row_count // block_n), -(-width // block_k)))
            code_width = width // 2 if encoding.name == "nvfp4" else width
            if source.shape[-1].value != code_width or scales.shape != expected.shape:
                raise IRSchemaError("External quantization scales must match the weight block grid.")
            if len(inputs) == 3 and (
                encoding.name != "nvfp4" or tensor_of(inputs[2].type).shape != tensor_type(
                    DType.FLOAT32, (*source.shape[:-2], 1, 1),
                ).shape
            ):
                raise IRSchemaError("A global NVFP4 scale must match each encoded matrix.")
        return QuantizedTensorType(attrs["logical_dtype"], (*source.shape[:-1], width), encoding)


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
