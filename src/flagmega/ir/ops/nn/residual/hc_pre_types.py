# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hc pre types."""

from math import isfinite

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType
from flagmega.ir.formats.quantized import BLOCK_BYTES
from flagmega.ir.ops.core import OpDefinition, PythonCall
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_ir_type, placement_of, tensor_of


def _broadcast_result(inputs, result):
    types = tuple(node.type for node in inputs)
    placement = placement_of(*types)
    if placement is not None:
        if any(not all_broadcast(t) for t in types if isinstance(t, DistributedType)):
            raise IRSchemaError("Grouped stream operations require complete replicated inputs.")
        return broadcast_ir_type(result, placement)
    return result


def _f32_matrix(value):
    tensor = tensor_of(value)
    if tensor.rank != 2 or tensor.dtype != DType.FLOAT32 or not tensor.shape[1].is_fixed:
        raise IRSchemaError("Grouped stream operations require FP32 matrices with fixed feature width.")
    return tensor


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise IRSchemaError(f"{name} must be a positive integer.")
    return value


def _finite(attrs, names):
    for name in names:
        value = attrs[name]
        if type(value) not in (int, float) or not isfinite(value):
            raise IRSchemaError(f"{name} must be a finite number.")
        attrs[name] = float(value)
    return attrs


def _normalize_residual_rounding(attrs):
    if type(attrs["round_residual_product"]) is not bool:
        raise IRSchemaError("Residual multiplication rounding must be boolean.")
    if not attrs["round_residual_product"]:
        del attrs["round_residual_product"]
    return attrs


_HC_COUNT = 4
_HC_WIDTH = 2048
_HC_RANK = 256
_HC_DOWN_TILE = 8
_HC_UP_TILE = 16
_HC_PACKED = _HC_COUNT * _HC_WIDTH
_Q4_BYTES = BLOCK_BYTES["Q4_0"]
_TILED_U8 = "tiled_transposed"
_TILED_F16 = "tiled_transposed_f16_codes"
_TILED_LAYOUTS = (_TILED_U8, _TILED_F16)


def _hc_weight_layout(attrs):
    if attrs["weight_layout"] not in ("legacy", *_TILED_LAYOUTS):
        raise IRSchemaError("Unsupported packed HC Q4_0 weight layout.")
    return attrs


def _packed_row_bytes(k, layout):
    return k // 32 * (34 if layout == _TILED_F16 else _Q4_BYTES)


class _HcProjection(OpDefinition):
    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        return PythonCall(f"fm.get_definition({cls.op_name!r}).construct", call.positional, call.keywords)
