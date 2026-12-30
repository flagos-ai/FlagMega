# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateless 2D convolution on NHWC feature maps with HWIO weights."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from flagmega.errors import IRSchemaError
from flagmega.ir.core.model import DistributedType, IRType, Node, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    tensor_nbytes,
)
from flagmega.ir.types import DType
from flagmega.ir.types.distributed_inference import all_broadcast, broadcast_type, placement_of, tensor_of
from flagmega.ir.types.type_pattern import is_tensor

_FLOAT_DTYPES = frozenset({DType.BFLOAT16, DType.FLOAT16, DType.FLOAT32})


def _parse_pair(raw, name: str, *, allow_zero: bool) -> tuple[int, int]:
    if isinstance(raw, int) and not isinstance(raw, bool):
        pair = (raw, raw)
    elif isinstance(raw, (tuple, list)) and len(raw) == 2 and all(type(v) is int for v in raw):
        pair = (raw[0], raw[1])
    else:
        raise IRSchemaError(f"nn.conv2d {name} must be an int or pair of ints.")
    low = 0 if allow_zero else 1
    if any(v < low for v in pair):
        raise IRSchemaError(f"nn.conv2d {name} entries must be >= {low}.")
    return pair


@op_definition("nn.conv2d", namespace="nn", functional_name="conv2d", display_name="NN.Conv2d")
class Conv2d(OpDefinition):
    distribution_strategy = "broadcast"
    standalone_task_domain = True
    value = input_parameter(is_tensor())
    weight = input_parameter(is_tensor())
    bias = input_parameter(is_tensor())
    padding = attribute_parameter(default=(0, 0))
    stride = attribute_parameter(default=(1, 1))

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        attrs["padding"] = _parse_pair(attrs["padding"], "padding", allow_zero=True)
        attrs["stride"] = _parse_pair(attrs["stride"], "stride", allow_zero=False)
        return attrs

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        if len(inputs) != 3:
            raise IRSchemaError("nn.conv2d expects (value, weight, bias).")
        val_t = cls.value.type_of(inputs)
        w_t = cls.weight.type_of(inputs)
        b_t = cls.bias.type_of(inputs)
        all_types = [val_t, w_t, b_t]
        val, w, b = (tensor_of(t) for t in (val_t, w_t, b_t))
        if val.dtype not in _FLOAT_DTYPES or w.dtype not in _FLOAT_DTYPES or b.dtype not in _FLOAT_DTYPES:
            raise IRSchemaError("nn.conv2d requires floating-point value, weight, and bias.")
        if val.rank != 3 or w.rank != 4 or b.rank != 1:
            raise IRSchemaError("nn.conv2d expects value [H,W,C], weight [KH,KW,C,N], and bias [N].")
        if not (all(d.is_fixed for d in val.shape) and all(d.is_fixed for d in w.shape) and b.shape[0].is_fixed):
            raise IRSchemaError("nn.conv2d requires fixed spatial and channel extents.")
        h, width, cin = (d.fixed_value for d in val.shape)
        kh, kw, w_cin, cout = (d.fixed_value for d in w.shape)
        if w_cin != cin or b.shape[0].fixed_value != cout:
            raise IRSchemaError("nn.conv2d weight/bias channels do not match input.")
        pad_h, pad_w = attrs["padding"]
        str_h, str_w = attrs["stride"]
        out_h = (h + 2 * pad_h - kh) // str_h + 1
        out_w = (width + 2 * pad_w - kw) // str_w + 1
        if out_h <= 0 or out_w <= 0:
            raise IRSchemaError("nn.conv2d output spatial extent must be positive.")
        logical = tensor_type(val.dtype, (out_h, out_w, cout), layout=val.layout)
        placement = placement_of(*all_types)
        if placement is None:
            return logical
        if not all(isinstance(t, DistributedType) and all_broadcast(t) for t in all_types):
            raise IRSchemaError("Distributed nn.conv2d requires replicated inputs.")
        return broadcast_type(logical, placement)

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(bytes_written=tensor_nbytes(tensor_of(node.type)), notes=("conv2d",))


__all__ = ["Conv2d"]
