# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hc pre projections."""

from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import NoneType, TupleType, logical_type, tensor_type
from flagmega.ir.ops.core import (
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.nn.residual.hc_pre_types import (
    _HC_COUNT,
    _HC_PACKED,
    _HC_RANK,
    _HC_WIDTH,
    _broadcast_result,
    _f32_matrix,
    _finite,
    _hc_weight_layout,
    _HcProjection,
    _packed_row_bytes,
    _positive_int,
)
from flagmega.ir.ops.nn.residual.hc_pre_values import _numpy_bf16, _numpy_f32, _numpy_sigmoid
from flagmega.ir.types import DType
from flagmega.ir.types.dim_expr import dim_min
from flagmega.ir.types.distributed_inference import tensor_of
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor


@op_definition("nn.hc_norm_down_gate")
class HcNormDownGate(_HcProjection):
    streams = input_parameter(is_tensor())
    residual = input_parameter(is_tensor() | is_none())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter()
    down_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias", "down_scale"))
        if attrs["epsilon"] <= 0:
            raise IRSchemaError("HC RMS epsilon must be positive.")
        return _hc_weight_layout(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, residual, weight, down = (logical_type(node.type) for node in inputs)
        packed = tensor_type("float32", (1, _HC_PACKED))
        rows = down.shape[0].value if down.rank == 2 else None
        if (streams != packed or residual not in (packed, NoneType())
                or any(not dim.is_fixed for dim in weight.shape)
                or prod(dim.fixed_value for dim in weight.shape) != _HC_PACKED
                or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or rows not in (_HC_RANK, _HC_RANK + _HC_COUNT)
                or down != tensor_type("uint8", (rows, _packed_row_bytes(_HC_PACKED, attrs["weight_layout"])))):
            raise IRSchemaError("HC normalization and down projection require the packed single-row decode ABI.")
        fields = [packed, tensor_type("float32", (1, _HC_RANK))]
        if rows > _HC_RANK:
            fields.append(tensor_type("float32", (1, _HC_COUNT)))
        if residual == packed:
            fields.append(packed)
        return _broadcast_result(inputs, TupleType(tuple(fields)))


@op_definition("nn.hc_up_collapse")
class HcUpCollapse(_HcProjection):
    norm_x = input_parameter(is_tensor())
    head = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    stream_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        return _hc_weight_layout(_finite(super().normalize_attrs(attributes), ("stream_scale",)))

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm, head, weight = (logical_type(node.type) for node in inputs)
        if (norm != tensor_type("float32", (1, _HC_PACKED))
                or head != tensor_type("float32", (1, _HC_RANK))
                or weight != tensor_type("uint8", (_HC_PACKED, _packed_row_bytes(_HC_RANK, attrs["weight_layout"])))):
            raise IRSchemaError("HC up projection and collapse require the packed single-row decode ABI.")
        return _broadcast_result(inputs, tensor_type("float32", (1, _HC_WIDTH)))


@op_definition(
    "nn.hc8_up_collapse", namespace="nn", functional_name="hc8_up_collapse", display_name="NN.Hc8UpCollapse"
)
class Hc8UpCollapse(OpDefinition):
    norm_x = input_parameter(is_tensor() & (has_rank(2) | has_rank(3)))
    head = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    up_scale = input_parameter(is_tensor() & has_rank(2))
    reconstruction = variadic_input_parameter(is_tensor())
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    capture_tap = attribute_parameter(default=False)
    tap_window = attribute_parameter(default=None)
    output_dtype = attribute_parameter(default="float32")
    weight_bias = attribute_parameter(default=0.0)
    const_evaluable = True
    numpy_materializable = True

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale", "weight_bias"))
        _positive_int(attrs["hc_count"], "hc_count")
        if type(attrs["capture_tap"]) is not bool:
            raise IRSchemaError("Hc8UpCollapse capture_tap must be boolean.")
        if attrs["output_dtype"] not in (DType.FLOAT32, DType.BFLOAT16):
            raise IRSchemaError("Hc8UpCollapse mixed output must be FP32 or BF16.")
        attrs["output_dtype"] = DType(attrs["output_dtype"]).value
        if attrs["output_dtype"] == "float32":
            del attrs["output_dtype"]
        window = attrs.get("tap_window")
        if window is None:
            attrs.pop("tap_window", None)
        elif not attrs["capture_tap"] or type(window) is not int or window <= 0:
            raise IRSchemaError("Hc8UpCollapse tap_window requires a positive row count and capture_tap.")
        if not attrs["weight_bias"]:
            del attrs["weight_bias"]
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm = tensor_of(inputs[0].type)
        head = _f32_matrix(inputs[1].type)
        weight = tensor_of(inputs[2].type)
        scale = tensor_of(inputs[3].type)
        count = attrs["hc_count"]
        if (norm.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or not all(dim.is_fixed for dim in norm.shape[1:]) or norm.shape[0] != head.shape[0]):
            raise IRSchemaError("Hc8UpCollapse requires matched norm_x and head token dimensions.")
        tokens = norm.shape[0]
        packed = prod(dim.fixed_value for dim in norm.shape[1:])
        reconstruction = cls.reconstruction.type_of(inputs)
        if reconstruction:
            sizes = {packed}
            if tokens.is_fixed:
                sizes.add(tokens.fixed_value * packed)
            if len(reconstruction) != 2 or norm.dtype != DType.BFLOAT16:
                raise IRSchemaError("Hc8UpCollapse reconstruction requires BF16 streams, inverse RMS and weights.")
            inverse, affine = map(tensor_of, reconstruction)
            if (inverse != tensor_type("float32", (tokens, count))
                    or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                    or not all(dim.is_fixed for dim in affine.shape)
                    or prod(dim.fixed_value for dim in affine.shape) not in sizes):
                raise IRSchemaError("Hc8UpCollapse requires matching inverse RMS and normalization weights.")
        elif norm.rank != 2:
            raise IRSchemaError("Hc8UpCollapse norm_x must be a matrix.")
        rank = head.shape[1].fixed_value
        if (packed < count or packed % count or rank % 32
                or weight != tensor_type("uint8", (packed, rank))
                or scale != tensor_type("float16", (packed, rank // 32))):
            raise IRSchemaError("Hc8UpCollapse requires block-32 INT8 up weights with FP16 scales.")
        shape = (tokens, packed // count)
        mixed = tensor_type(attrs.get("output_dtype", "float32"), shape)
        tap_rows = dim_min(tokens, attrs["tap_window"]) if "tap_window" in attrs else tokens
        capture = tensor_type("bfloat16", (tap_rows, shape[1]))
        result = TupleType((mixed, capture)) if attrs["capture_tap"] else mixed
        return _broadcast_result(inputs, result)

    @classmethod
    def materialize_numpy(cls, node, arguments, context):
        norm, head, weight, scale, *reconstruction = arguments
        np = context.numpy
        norm_f32 = _numpy_f32(norm, np)
        if reconstruction:
            inverse, affine = reconstruction
            grouped = norm_f32.reshape(norm.shape[0], node.attrs["hc_count"], -1)
            flat = (grouped * inverse[:, :, None]).reshape(norm.shape[0], -1)
            flat *= _numpy_f32(affine, np).reshape(-1, flat.shape[1]) + node.attrs.get("weight_bias", 0.0)
            norm_f32 = _numpy_f32(_numpy_bf16(flat, np), np)
        codes = weight.view(np.int8).astype(np.float32).reshape(weight.shape[0], -1, 32)
        w = (codes * scale.astype(np.float32)[:, :, None]).reshape(weight.shape)
        up = head.astype(np.float32) @ w.T
        shape = (norm_f32.shape[0], node.attrs["hc_count"], -1)
        mixed = (norm_f32 * _numpy_sigmoid(up, np)).reshape(shape).sum(axis=1) * node.attrs["stream_scale"]
        bf16 = _numpy_bf16(mixed, np)
        if node.attrs.get("output_dtype") == "bfloat16":
            mixed = bf16
        if node.attrs.get("capture_tap"):
            return mixed, bf16[-node.attrs.get("tap_window", len(bf16)):]
        return mixed
