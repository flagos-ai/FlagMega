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
from flagmega.ir.types.quantized_type import QuantEncoding, QuantizedTensorType, StorageLayout, quant_encoding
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
    swizzled_scales = attribute_parameter(default=False)
    scale_block_rows = attribute_parameter(default=128)
    planar_layout = attribute_parameter(default=None)
    planar_tile_n = attribute_parameter(default=None)
    const_evaluable = True
    supports_broadcast_lifting = False

    @classmethod
    def _normalize_native_planar(cls, attrs, native: str) -> dict[str, object]:
        from flagmega.ir.formats.weight_storage import PLANAR_Q4_LAYOUTS

        planar_layout = attrs["planar_layout"]
        planar_tile_n = attrs["planar_tile_n"]
        if planar_layout is None:
            if planar_tile_n is not None:
                raise IRSchemaError("planar_tile_n requires planar_layout.")
            return {}
        if native != "Q4_0" or planar_layout not in PLANAR_Q4_LAYOUTS:
            raise IRSchemaError("Planar Q4_0 layout requires native_encoding='Q4_0' and a valid layout.")
        result: dict[str, object] = {"planar_layout": planar_layout}
        if planar_layout == "matrix":
            if planar_tile_n is not None:
                raise IRSchemaError("Planar matrix layout does not accept planar_tile_n.")
            return result
        if type(planar_tile_n) is not int or planar_tile_n <= 0:
            raise IRSchemaError("Tiled planar Q4_0 layout requires a positive integer planar_tile_n.")
        result["planar_tile_n"] = planar_tile_n
        return result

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
            if (
                any(attrs[key] is not None for key in ("logical_dtype", "native_encoding", "scale_block",
                                                       "dequant_dtype", "planar_layout", "planar_tile_n"))
                or attrs["global_scale"] != 1 or attrs["swizzled_scales"]
            ):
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
            normalized["native_encoding"] = native
            normalized.update(cls._normalize_native_planar(attrs, native))
        else:
            if attrs["planar_layout"] is not None or attrs["planar_tile_n"] is not None:
                raise IRSchemaError("Planar Q4_0 layout requires native_encoding='Q4_0'.")
            block = attrs["scale_block"]
            if not isinstance(block, (tuple, list)) or len(block) != 2 or any(
                type(extent) is not int or extent <= 0 for extent in block
            ):
                raise IRSchemaError("Scaled codes require positive block dimensions.")
            normalized["scale_block"] = tuple(block)
            if attrs["dequant_dtype"] is not None:
                normalized["dequant_dtype"] = data_type(attrs["dequant_dtype"]).value
            normalized["global_scale"] = float(attrs["global_scale"])
            if attrs["swizzled_scales"]:
                if encoding.name != "nvfp4" or tuple(block) != (1, 16):
                    raise IRSchemaError("Swizzled scales are only valid for block-16 NVFP4 weights.")
                block_rows = attrs["scale_block_rows"]
                if type(block_rows) is not int or block_rows not in (32, 64, 128):
                    raise IRSchemaError("Swizzled NVFP4 scale_block_rows must be 32, 64, or 128.")
                normalized["swizzled_scales"] = True
                if block_rows != 128:
                    normalized["scale_block_rows"] = block_rows
            elif attrs["scale_block_rows"] != 128:
                raise IRSchemaError("scale_block_rows requires swizzled_scales=True.")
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
            from flagmega.ir.formats.weight_storage import PLANAR_Q4_F16_BLOCK_BYTES

            native = attrs["native_encoding"]
            blocks, tail = divmod(width, block_elements(native))
            planar_layout = attrs.get("planar_layout")
            block_bytes = (
                PLANAR_Q4_F16_BLOCK_BYTES if planar_layout == "tiled_transposed_f16_codes" else BLOCK_BYTES[native]
            )
            if source.dtype != DType.UINT8 or tail or source.shape[-1].value != blocks * block_bytes:
                raise IRSchemaError("Native weight rows must contain the declared quantization blocks.")
            if (tile_n := attrs.get("planar_tile_n")) is not None and (
                not source.shape[-2].is_fixed or source.shape[-2].fixed_value % tile_n
            ):
                raise IRSchemaError("Tiled planar Q4_0 rows must be divisible by planar_tile_n.")
        else:
            block_n, block_k = attrs["scale_block"]
            row_count = source.shape[-2].value
            scales = tensor_of(inputs[1].type)
            swizzled = bool(attrs.get("swizzled_scales", False))
            block_rows = int(attrs.get("scale_block_rows", 128))
            scale_rows = (
                ((row_count + block_rows - 1) // block_rows) * block_rows
                if swizzled
                else -(-row_count // block_n)
            )
            scale_cols = (((-(-width // block_k)) + 3) // 4) * 4 if swizzled else -(-width // block_k)
            expected = tensor_type(scales.dtype, (*source.shape[:-2], scale_rows, scale_cols))
            code_width = width // 2 if encoding.name == "nvfp4" else width
            if source.shape[-1].value != code_width or scales.shape != expected.shape:
                raise IRSchemaError("External quantization scales must match the weight block grid.")
            if len(inputs) == 3 and (
                encoding.name != "nvfp4" or tensor_of(inputs[2].type).shape != tensor_type(
                    DType.FLOAT32, (*source.shape[:-2], 1, 1),
                ).shape
            ):
                raise IRSchemaError("A global NVFP4 scale must match each encoded matrix.")
        if attrs.get("swizzled_scales"):
            block_rows = int(attrs.get("scale_block_rows", 128))
            layout = StorageLayout(
                "swizzled_mma",
                tile_shape=() if block_rows == 128 else (block_rows, 4),
            )
        elif "planar_layout" in attrs:
            tile_n = attrs.get("planar_tile_n")
            layout = StorageLayout(
                "tiled_panel",
                tile_shape=(tile_n,) if tile_n is not None else (),
                opaque_tag=attrs["planar_layout"],
            )
        else:
            layout = StorageLayout("row_major")
        return QuantizedTensorType(attrs["logical_dtype"], (*source.shape[:-1], width), encoding, layout=layout)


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
