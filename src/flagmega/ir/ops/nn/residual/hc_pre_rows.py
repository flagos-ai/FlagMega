# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hc pre rows."""

from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import NoneType, TupleType, logical_type, tensor_type
from flagmega.ir.ops.core import OpDefinition, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.nn.residual.hc_pre_types import (
    _HC_COUNT,
    _HC_PACKED,
    _HC_RANK,
    _HC_WIDTH,
    _broadcast_result,
    _finite,
    _HcProjection,
    _normalize_residual_rounding,
)
from flagmega.ir.types import DType
from flagmega.ir.types.type_pattern import has_rank, is_none, is_tensor


@op_definition("nn.hc_up_collapse_rows")
class HcUpCollapseRows(_HcProjection):
    """The up projection of a prefill chunk (FP16 operands, FP32 sums), its sigmoid gate and the stream collapse."""

    streams = input_parameter(is_tensor())
    inverse = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    head = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    stream_scale = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    weight_encoding = attribute_parameter(default="Q4_0X8")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("stream_scale", "weight_bias"))
        if attrs["hc_count"] != _HC_COUNT or attrs["weight_encoding"] != "Q4_0X8":
            raise IRSchemaError("HC up projection and collapse over rows needs four streams and Q4_0X8 weights.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, inverse, affine, head, weight = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or head.rank != 2 or not affine.shape
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, affine, head) for dim in tensor.shape)):
            raise IRSchemaError("HC up projection and collapse over rows requires positive static dense ranks.")
        tokens, packed = streams.shape
        rank = head.shape[1]
        if (streams.dtype != DType.FLOAT32 or inverse != tensor_type("float32", (tokens, _HC_COUNT))
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or prod(dim.fixed_value for dim in affine.shape) != packed.fixed_value
                or head.dtype not in (DType.FLOAT16, DType.FLOAT32) or head.shape[0] != tokens
                or packed.fixed_value % _HC_COUNT or rank.fixed_value % 256
                or weight != tensor_type("uint8", (packed, rank.fixed_value // 256 * 144))):
            raise IRSchemaError("HC up projection and collapse over rows needs matching dense rows.")
        return _broadcast_result(inputs, tensor_type("float32", (tokens, packed.fixed_value // _HC_COUNT)))


@op_definition("nn.hc_inject_norm_rows")
class HcInjectNormRows(_HcProjection):
    """Optional gated injection, then (updated streams?, FP16 normalized streams, inverse RMS per stream)."""

    streams = input_parameter(is_tensor())
    value = input_parameter(is_tensor() | is_none())
    injection = input_parameter(is_tensor() | is_none())
    norm_weight = input_parameter(is_tensor())
    hc_count = attribute_parameter()
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias"))
        if attrs["hc_count"] != _HC_COUNT or attrs["epsilon"] <= 0:
            raise IRSchemaError("HC injection and norm over rows needs four streams and a positive epsilon.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, value, injection, affine = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or not affine.shape
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, affine) for dim in tensor.shape)):
            raise IRSchemaError("HC injection and norm over rows requires positive static dense ranks.")
        tokens, packed = streams.shape
        inject = not isinstance(value, NoneType)
        if (streams.dtype != DType.FLOAT32 or packed.fixed_value % _HC_COUNT
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or prod(dim.fixed_value for dim in affine.shape) != packed.fixed_value
                or inject != (not isinstance(injection, NoneType))
                or inject and (value != tensor_type("float32", (tokens, packed.fixed_value // _HC_COUNT))
                               or injection != tensor_type("float32", (tokens, _HC_COUNT)))):
            raise IRSchemaError("HC injection and norm over rows needs matching dense FP32 rows.")
        outputs = (tensor_type("float16", streams.shape), tensor_type("float32", (tokens, _HC_COUNT)))
        return _broadcast_result(inputs, TupleType((streams, *outputs) if inject else outputs))


@op_definition("nn.hc_inject_routed_rows")
class HcInjectRoutedRows(_HcProjection):
    """streams[t, s] + (sum over routes of rows[t * routes + r] + shared[t] * shared_gate[t]) * injection[t, s]."""

    streams = input_parameter(is_tensor())
    rows = input_parameter(is_tensor())
    shared = input_parameter(is_tensor())
    shared_gate = input_parameter(is_tensor())
    injection = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, rows, shared, gate, injection = (logical_type(node.type) for node in inputs)
        if (streams.rank != 2 or rows.rank != 2
                or any(not dim.is_fixed or dim.fixed_value <= 0
                       for tensor in (streams, rows) for dim in tensor.shape)):
            raise IRSchemaError("Injection of routed rows requires positive static 2D streams and rows.")
        tokens, packed = (dim.fixed_value for dim in streams.shape)
        width = packed // _HC_COUNT
        if (streams.dtype != DType.FLOAT32 or packed % _HC_COUNT or rows.shape[0].fixed_value % tokens
                or rows.dtype not in (DType.FLOAT32, DType.FLOAT16)
                or rows != tensor_type(rows.dtype, (rows.shape[0], width))
                or shared != tensor_type("float32", (tokens, width))
                or gate != tensor_type("float32", (tokens, 1))
                or injection != tensor_type("float32", (tokens, _HC_COUNT))):
            raise IRSchemaError("Injection of routed rows needs matching dense rows (FP32/FP16 routes).")
        return _broadcast_result(inputs, streams)


@op_definition("nn.hc8_pre_mix", namespace="nn", functional_name="hc8_pre_mix", display_name="NN.Hc8PreMix")
class Hc8PreMix(OpDefinition):
    """Normalize and mix a small token batch with block-32 INT8 stream projections."""

    streams = input_parameter(is_tensor() & has_rank(2))
    residual = input_parameter((is_tensor() & has_rank(2)) | is_none())
    injection = input_parameter((is_tensor() & has_rank(2)) | is_none())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor() & has_rank(2))
    down_scale = input_parameter(is_tensor() & has_rank(2))
    up_weight = input_parameter(is_tensor() & has_rank(2))
    up_scale = input_parameter(is_tensor() & has_rank(2))
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter(default=0.0)
    stream_scale = attribute_parameter()
    capture_tap = attribute_parameter(default=False)
    round_residual_product = attribute_parameter(default=False)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias", "stream_scale"))
        if attrs["epsilon"] <= 0 or type(attrs["capture_tap"]) is not bool:
            raise IRSchemaError("HC8 pre-mix requires positive epsilon and a boolean tap flag.")
        return _normalize_residual_rounding(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, residual, injection, affine, down, down_scale, up, up_scale = (
            logical_type(node.type) for node in inputs
        )
        from flagmega.ir.schemas.states.speculative_verify import MAX_SMALL_T
        from flagmega.ir.types.dim_expr import is_bounded_rows

        tokens = streams.shape[0]
        updated = tensor_type("float32", (tokens, _HC_PACKED))
        mixed = tensor_type("float32", (tokens, _HC_WIDTH))
        gates = tensor_type("float32", (tokens, _HC_COUNT))
        has_residual = not isinstance(residual, NoneType)
        rows = down.shape[0].fixed_value
        if (not is_bounded_rows(tokens, max_rows=MAX_SMALL_T) or streams != updated
                or (has_residual and (residual != mixed or injection != gates))
                or (not has_residual and not isinstance(injection, NoneType))
                or affine.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or any(not dim.is_fixed for dim in affine.shape)
                or prod(dim.fixed_value for dim in affine.shape) != _HC_PACKED
                or rows not in (_HC_RANK, _HC_RANK + _HC_COUNT)
                or down != tensor_type("uint8", (rows, _HC_PACKED))
                or down_scale != tensor_type("float16", (rows, _HC_PACKED // 32))
                or up != tensor_type("uint8", (_HC_PACKED, _HC_RANK))
                or up_scale != tensor_type("float16", (_HC_PACKED, _HC_RANK // 32))):
            raise IRSchemaError("HC8 pre-mix requires bounded token rows, four streams and block-32 INT8 weights.")
        fields = [mixed]
        if attrs["capture_tap"]:
            fields.append(tensor_type("bfloat16", (tokens, _HC_WIDTH)))
        if rows > _HC_RANK:
            fields.append(gates)
        if has_residual:
            fields.append(updated)
        return _broadcast_result(inputs, TupleType(tuple(fields)))
